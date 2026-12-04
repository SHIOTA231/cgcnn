import os
import csv
import json
import hashlib
import tempfile
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pymatgen.core import Structure


class GaussianDistance(object):
    """
    距離(Å)をガウス基底関数で多次元ベクトル(u_fea)に展開するクラス
    """
    def __init__(self, dmin=0, dmax=8.0, step=0.2,):
        self.r_ij = np.arange(dmin, dmax + step, step) 
        self.siguma = step
    def expand(self, distances):
        """
        distances: (E_total,) の1次元アレイ/テンソル
        return: (E_total, nbr_fea_len) の2次元ガウス展開テンソル
        """
        return np.exp(-((distances[:, np.newaxis] - self.r_ij) ** 2) / (self.siguma ** 2))  #u_(i,j)kをガウス動径で多次元ベクトルに変換することによって、連続値を表現している。

class CIFDataset(Dataset):
    """
    CIFファイル群と id_prop.csv からグラフ構造データを動的に生成するDataset
    """
    def __init__(self, data_dir, max_num_nbr=12, radius=8.0, dmin=0, step=0.2,
                 cache_graphs=True):
        project_dir = Path(__file__).resolve().parent
        data_path = Path(data_dir).expanduser()
        if not data_path.is_absolute():
            data_path = project_dir / data_path
        self.data_dir = str(data_path)                                                          #結晶構造CIFと教師データ格納フォルダ
        self.max_num_nbr = max_num_nbr                                                          #最大近傍原子数
        self.radius = radius                                                                    #カットオフ半径
        # data/regression/formation_energy_per_atom の2つ上の階層の cifs フォルダを参照
        self.cif_dir = str(project_dir / 'data' / 'cifs')
        # 1. atom_init.json の読み込み
        atom_init_path = project_dir / 'data' / 'atom_init.json'
        assert os.path.exists(atom_init_path), f"{atom_init_path} が存在しません"
        with open(atom_init_path) as f:
            atom_init = json.load(f)                                                            #json形式の辞書を読み込むためのおまじない
        # 原子番号(int) -> 92次元Tensor
        self.atom_features = {int(k): torch.Tensor(v) for k, v in atom_init.items()}            #kは原子番号を表す文字列"1"。それを数字に変換する。その原子番号の特徴量ベクトルをtorch.Tensorに変換して辞書に格納する。
        # 2. id_prop.csv の読み込み (ID と ターゲット物性値)
        id_prop_path = os.path.join(self.data_dir, 'id_prop.csv')
        assert os.path.exists(id_prop_path), f"{id_prop_path} が存在しません"
        with open(id_prop_path) as f:       
            reader = csv.reader(f)
            self.id_prop_data = [row for row in reader]
        # 3. ガウス展開器の準備
        self.gdf = GaussianDistance(dmin=dmin, dmax=self.radius, step=step)         
        self.cache_graphs = cache_graphs
        self.cache_dir = Path(self.data_dir) / '.graph_cache'
        if cache_graphs:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.atom_init_path = atom_init_path
        self.dmin = dmin
        self.step = step

    def __len__(self):
        return len(self.id_prop_data)                                               #何個のリストがあるかを返す。つまり、何個の結晶構造があるかを返す。

    def __getitem__(self, idx):
        cif_id, target = self.id_prop_data[idx]
        graph = self._get_graph(cif_id)
        return graph, torch.tensor([float(target)], dtype=torch.float32)

    def _get_graph(self, cif_id):
        cif_path = Path(self.cif_dir) / f'{cif_id}.cif'
        if not self.cache_graphs:
            return self._build_graph(str(cif_path))
        # 内容が変わればキーを変える。共有ストレージ上でも同じグラフを再利用できる。
        source = (str(cif_path.resolve()), cif_path.stat().st_size,
                  cif_path.stat().st_mtime_ns, self.atom_init_path.stat().st_size,
                  self.atom_init_path.stat().st_mtime_ns, self.max_num_nbr,
                  self.radius, self.dmin, self.step, 1)
        key = hashlib.sha256(repr(source).encode('utf-8')).hexdigest()
        cache_path = self.cache_dir / f'{key}.pt'
        if cache_path.is_file():
            try:
                return torch.load(cache_path, map_location='cpu', weights_only=True)
            except (OSError, RuntimeError, ValueError):
                pass  # 不完全なキャッシュはCIFから作り直す
        graph = self._build_graph(str(cif_path))
        # 複数ワーカーが同じ結晶を処理しても途中までのファイルを読ませない。
        fd, temp_path = tempfile.mkstemp(dir=self.cache_dir, suffix='.pt')
        try:
            with os.fdopen(fd, 'wb') as f:
                torch.save(graph, f)
            os.replace(temp_path, cache_path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        return graph

    def _build_graph(self, cif_path):
        # CIFファイルの読み込み (pymatgen)siteの情報(x,y,z)を取得
        crystal = Structure.from_file(cif_path)                                     #pymatgenのStructureクラスを使って、CIFファイルから結晶構造を読み込む。crystalは結晶構造の情報が入ったオブジェクト。
        # 1. 原子特徴量 (v_fea) の構築
        atom_fea = torch.vstack([self.atom_features[site.specie.Z] for site in crystal]) # Shape: (N, 92),Zは原子番号を表す。よって結晶内Nこの原子を取得し、N×92のテンソルを作成する。
        # 2. 近傍原子の検索 (8.0 Å以内)

        #edge_idxの作成
        all_nbrs = crystal.get_all_neighbors(self.radius, include_index=True)               #pymatgenで定義されたget_all_neighbors。self.radius 以内の近傍を探し距離順に並べて(include_index=true)、最大max_num_nbr個絞る。
        all_nbrs_sorted = []                                                            #最初は空っぽ。all_nbrs[i]は原子iの近傍データを集めたリスト
        for nbrs in all_nbrs:                                                           #その中のnbr[近傍原子の情報、距離、近傍原子の番号、周期画像の情報]に相当する一件を
            # 距離が近い順にソートし、最大近傍数 max_num_nbr (12個) に制限
            nbrs = sorted(nbrs, key=lambda x: x[1])                                         #x[0]は周りの原子の情報が丸ごと入ったデータ、x[1]は距離、x[2]はsiteのindex。x[1]の距離を基準にソートする。
            all_nbrs_sorted.append(nbrs[:self.max_num_nbr])                                 #からのリストに、新しくリストを作成し、その原子の近傍原子の情報を入れる。最大12個まで。それを繰り返し、すべての原子の近傍原子情報を入れる。
        # 近傍原子のall_nbrs_sortedから、my_cgcnn.pyへ直接入力できるedge_idxとu_feaのテンソルを作る処理
        nbr_i_idx, nbr_j_idx, distances = [], [], []
        for i, nbrs in enumerate(all_nbrs_sorted):                              #iを選ぶループ
            for nbr in nbrs:                                                    #nbrsの中の近傍原子を選ぶル ープ
                nbr_i_idx.append(i)                                             # 受け手原子(i) nbr_i_idx=[0,0,1]のようにリストを作成
                nbr_j_idx.append(nbr[2])                                        # 送り手原子(j)nbr[2]にある　3, 2, 0をnbr_j_idxリストに格納nbr_j_idx=[3, 2, 0]
                distances.append(nbr[1])                                        # 距離 r_ijnbr[1]　2.1, 2.4, 1.8をdistancesリストに格納

        nbr_i_idx = torch.LongTensor(nbr_i_idx)     #LongTensorに変換することで、整数のテンソルに変換する。
        nbr_j_idx = torch.LongTensor(nbr_j_idx)
        edge_idx = torch.stack([nbr_i_idx, nbr_j_idx], dim=0) # Shape: (2, E),dim=0で縦に結合する。1行目が送り手、2行目が受け手の原子番号を表す。
        # 3. 距離のガウス展開 (u_fea)
        distances = np.array(distances) # Shape: (E,)、二原子間の実際の距離をただ順番に並べた１次元配列（例: [1.5, 2.1, 1.5, 2.1, ...]
        u_fea = torch.Tensor(self.gdf.expand(distances)) # Shape: (E, 41)、expand関数で距離をガウス展開して、E個の近傍原子間の距離を41次元のベクトルに変換する。*self.gdf.は引数ではない
        return atom_fea, u_fea, edge_idx


class CIFStructureDataset(Dataset):
    """正解値のないCIFファイルからCGCNN用グラフを作るDataset。"""
    def __init__(
        self, cif_dir, material_ids=None, max_num_nbr=12, radius=8.0,
        dmin=0, step=0.2,
    ):
        project_dir = Path(__file__).resolve().parent
        cif_path = Path(cif_dir).expanduser()
        if not cif_path.is_absolute():
            cif_path = project_dir / cif_path
        if not cif_path.is_dir():
            raise FileNotFoundError(f"CIFフォルダがありません: {cif_path}")

        if material_ids is None:
            self.cif_files = sorted(
                path for path in cif_path.iterdir()
                if path.is_file() and path.suffix.lower() == '.cif'
            )
        else:
            self.cif_files = [
                cif_path / f'{str(material_id).strip()}.cif'
                for material_id in material_ids
            ]
            missing = [path.name for path in self.cif_files if not path.is_file()]
            if missing:
                preview = ', '.join(missing[:10])
                raise FileNotFoundError(
                    f"候補IDに対応するCIFが{len(missing)}件ありません: {preview}"
                )
        if not self.cif_files:
            raise FileNotFoundError(f"CIFファイルがありません: {cif_path}")

        atom_init_path = project_dir / 'data' / 'atom_init.json'
        if not atom_init_path.is_file():
            raise FileNotFoundError(f"{atom_init_path} がありません")
        with open(atom_init_path, encoding='utf-8') as f:
            atom_init = json.load(f)
        self.atom_features = {
            int(key): torch.tensor(value, dtype=torch.float32)
            for key, value in atom_init.items()
        }
        self.max_num_nbr = max_num_nbr
        self.radius = radius
        self.gdf = GaussianDistance(dmin=dmin, dmax=radius, step=step)

    def __len__(self):
        return len(self.cif_files)

    def __getitem__(self, idx):
        cif_file = self.cif_files[idx]
        crystal = Structure.from_file(str(cif_file))
        atom_fea = torch.vstack(
            [self.atom_features[site.specie.Z] for site in crystal]
        )

        all_nbrs = crystal.get_all_neighbors(self.radius, include_index=True)
        nbr_i_idx, nbr_j_idx, distances = [], [], []
        for i, nbrs in enumerate(all_nbrs):
            nbrs = sorted(nbrs, key=lambda x: x[1])[:self.max_num_nbr]
            for nbr in nbrs:
                nbr_i_idx.append(i)
                nbr_j_idx.append(nbr[2])
                distances.append(nbr[1])

        edge_idx = torch.stack(
            [torch.LongTensor(nbr_i_idx), torch.LongTensor(nbr_j_idx)], dim=0
        )
        u_fea = torch.Tensor(self.gdf.expand(np.asarray(distances)))
        return (atom_fea, u_fea, edge_idx), cif_file.stem


def collate_fn(dataset_list):       #照合
    """
    DataLoader がバッチ化する際に呼び出す関数
    複数の結晶の atom_fea, u_fea, edge_idx を縦に連結し、B_idx (crystal_atom_idx) を生成する
    """
    batch_atom_fea = []
    batch_u_fea = []
    batch_edge_idx = []
    crystal_atom_idx = []
    batch_target = []

    base_atom_idx = 0
    for i, ((atom_fea, u_fea, edge_idx), target) in enumerate(dataset_list):
        num_atoms = atom_fea.shape[0]   #shape[0]は原子数Nを表す。atom_feaは(N, 92)のテンソルなので、shape[0]でNを取得する。
        batch_atom_fea.append(atom_fea)
        batch_u_fea.append(u_fea)
        # エッジインデックスを全原子IDのオフセット(base_atom_idx)分ずらして結合
        batch_edge_idx.append(edge_idx + base_atom_idx)     #2個目以降の結晶のedge_idxは、1個目の結晶の原子数分だけずらす必要がある。base_atom_idxは、これまでに結合した原子数を保持している。
        # どの原子がバッチ内の何番目の結晶に属するかを保持
        crystal_atom_idx.append(torch.arange(base_atom_idx, base_atom_idx + num_atoms))     #2個目以降の結晶の原子番号は、1個目の結晶の原子数分だけずらす必要がある。base_atom_idxは、これまでに結合した原子数を保持している。
        batch_target.append(target)
        base_atom_idx += num_atoms

    # 1つの巨大なテンソルへ縦結合 (Concat)
    atom_fea = torch.cat(batch_atom_fea, dim=0)
    u_fea = torch.cat(batch_u_fea, dim=0)
    edge_idx = torch.cat(batch_edge_idx, dim=1)         #dim=1で横に結合することで、(2, E_total)の形状になる。E_totalはバッチ内の全エッジ数の合計。
    target = torch.stack(batch_target, dim=0)

    return atom_fea, u_fea, edge_idx, crystal_atom_idx, target


def collate_cif_fn(dataset_list):
    """正解値なしCIFのグラフをバッチ化し、ID一覧も返す。"""
    batch_atom_fea = []
    batch_u_fea = []
    batch_edge_idx = []
    crystal_atom_idx = []
    cif_ids = []
    base_atom_idx = 0

    for (atom_fea, u_fea, edge_idx), cif_id in dataset_list:
        num_atoms = atom_fea.shape[0]
        batch_atom_fea.append(atom_fea)
        batch_u_fea.append(u_fea)
        batch_edge_idx.append(edge_idx + base_atom_idx)
        crystal_atom_idx.append(
            torch.arange(base_atom_idx, base_atom_idx + num_atoms)
        )
        cif_ids.append(cif_id)
        base_atom_idx += num_atoms

    return (
        torch.cat(batch_atom_fea, dim=0),
        torch.cat(batch_u_fea, dim=0),
        torch.cat(batch_edge_idx, dim=1),
        crystal_atom_idx,
        cif_ids,
    )

