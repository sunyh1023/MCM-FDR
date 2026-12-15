import scipy.io as sio
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torchvision.transforms as transforms
import torchvision

from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np
from PIL import Image, ImageDraw
import os
from PIL import ImageFilter
import random
import cv2
# provent the depandency of multiple threads.
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)


# -------------------------------------------------------------------------------
#                      Functional area.
# -------------------------------------------------------------------------------


def plain_transforms(img):
    """
    plain transformation operation.
    """
    return img


def coil(root, n_objs=20, n_views=3):
    """
    Download: 
    https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php

    1. coil-20: 
    http://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-unproc.zip


    2. coil-100:
    http://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip
    """
    if os.path.isfile(os.path.join(root, f"coil-{n_objs}/{n_views}v-cache.pth")):
        print('load cache')
        X_train, X_test, y_train, y_test = torch.load(os.path.join(root, f"coil-{n_objs}/{n_views}v-cache.pth"))
        return X_train, X_test, y_train, y_test
    else:
        from skimage.io import imread
        from sklearn.model_selection import train_test_split
        assert n_objs in [20, 100]
        data_dir = os.path.join(root, f"coil-{n_objs}")
        img_size = (1, 128, 128) if n_objs == 20 else (3, 128, 128)
        n_imgs = 72

        n = (n_objs * n_imgs) // n_views

        views = []
        labels = []

        img_idx = np.arange(n_imgs)

        for obj in range(n_objs):
            obj_list = []
            np.random.seed(42)
            obj_img_idx = np.random.permutation(
                img_idx).reshape(n_views, n_imgs // n_views)
            labels += (n_imgs // n_views) * [obj]

            for view, indices in enumerate(obj_img_idx):
                sub_view = []
                for i, idx in enumerate(indices):
                    if n_objs == 20:
                        fname = os.path.join(data_dir, f"obj{obj + 1}__{idx}.png")
                        img = imread(fname)[None, ...]
                    else:
                        fname = os.path.join(
                            data_dir, f"obj{obj + 1}__{idx * 5}.png")
                        img = imread(fname)
                    if n_objs == 100:
                        img = np.transpose(img, (2, 0, 1))
                    sub_view.append(img)
                obj_list.append(np.array(sub_view))
            views.append(np.array(obj_list))
        views = np.array(views)
        views = np.transpose(views, (1, 0, 2, 3, 4, 5)
                            ).reshape(n_views, n, *img_size)
        cp = views.reshape(-1, *img_size)
        # print(cp.shape)
        # print(cp[:, 0, :].mean(), cp[:, 0, :].std())
        labels = np.array(labels)
        X_train_idx, X_test_idx, y_train, y_test = train_test_split(
            list(range(n)), labels, test_size=0.2, random_state=42)
        X_train, X_test = views[:, X_train_idx, :, :, :], views[:, X_test_idx, :, :, :] 
        # torch.save((X_train, X_test, y_train, y_test), os.path.join(root, f"coil-{n_objs}/{n_views}v-cache.pth"))
        # print('save cahce.')
        return X_train, X_test, y_train, y_test


def get_train_transformations(args, task='pretext'):
    need_hflip = args['training_augmentation'].hflip
    if task == 'standard':
        # Standard augmentation strategy
        return transforms.Compose([
            transforms.RandomResizedCrop(
                **args['training_augmentation']['random_resized_crop']),
            transforms.RandomHorizontalFlip() if need_hflip else plain_transforms,
            transforms.ToTensor()
        ])
    elif task == 'pretext':
        # Augmentation strategy from the SimCLR paper
        return transforms.Compose([
            transforms.RandomResizedCrop(
                **args['training_augmentation']['random_resized_crop']),
            transforms.RandomHorizontalFlip() if need_hflip else plain_transforms,
            transforms.RandomApply([
                transforms.ColorJitter(
                    **args['training_augmentation']['color_jitter'])
            ], p=args['training_augmentation']['color_jitter_random_apply']['p']),
            transforms.RandomGrayscale(
                **args['training_augmentation']['random_grayscale']),
            transforms.ToTensor(),
        ])
    else:
        raise ValueError(f'Invalid augmentation strategy {task}')


def get_val_transformations(args):
    # if args.experiment_name[:5] == 'cifar' or args.experiment_name[:5] == 'ctl10':
    #     return transforms.Compose([
    #         transforms.Resize((args.valid_augmentation.crop_size, args.valid_augmentation.crop_size))
    #     ])
    return transforms.Compose([
        transforms.Resize((args.valid_augmentation.crop_size, args.valid_augmentation.crop_size)),
        transforms.ToTensor()
    ])


def edge_transformation(img):
    """
    edge preprocess functuin.
    """
    trans = transforms.Compose([image_edge, transforms.ToPILImage()])
    return trans(img)


def image_edge(img):
    """
    :param img:
    :return:
    """
    img = np.array(img)
    dilation = cv2.dilate(img, np.ones((3, 3), np.uint8), iterations=1)
    edge = dilation - img
    return edge


def generate_tiny_dataset(name, dataset, sample_num=100):
    """
    Tiny data set for T-SNE to visualize the representation's structure.
    Only support EdgeMNIST, FashionMNIST.
    """
    assert name in ['EdgeMnist', 'FashionMnist']
    y = dataset.targets.unique()
    x1s = []
    x2s = []
    ys = []

    for _ in y:
        idx = dataset.targets == _
        x1, x2, yy = dataset.data[0][idx,
                                     :], dataset.data[1][idx, :], dataset.targets[idx]
        x1, x2, yy = x1[:sample_num], x2[:sample_num], yy[:sample_num]
        x1s.append(x1)
        x2s.append(x2)
        ys.append(yy)

    x1s = torch.vstack(x1s)
    x2s = torch.vstack(x2s)
    ys = torch.concat(ys)

    tiny_dataset = {
        "x1": x1s,
        "x2": x2s,
        "y": ys
    }
    os.makedirs("./experiments/tiny-data/", exist_ok=True)
    torch.save(tiny_dataset, f'./experiments/tiny-data/{name}_tiny.plk')


def pil_loader(path: str) -> Image.Image:
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


def align_office31(root):
    """
    This function will auto fill the lack data by color jitter method.
    The original Office dataset has 4,110 items. After alignment, it has 8,451 items
    """
    from tqdm import tqdm
    from glob import glob
    from torchvision.utils import save_image
    from sklearn.model_selection import train_test_split
    import json
    
    def padding_images(transform, image_dir, max_num):
        if len(image_dir) == max_num:
            return None
        index = torch.arange(len(image_dir))
        repeat_time = (max_num // len(image_dir))+1
        index = index.repeat(repeat_time)

        for n, idx in enumerate(index[:max_num-len(image_dir)]):
            img_path = image_dir[idx]
            new_path = f"{img_path[:-4]}_jitter_{n}.jpg"
            image = pil_loader(img_path)
            t_image = transform(image)
            save_image(t_image, new_path)

    views_mapping = {
        'A': 'amazon',
        'D': 'dslr',
        'W': 'webcam'
    }

    classes = ['paper_notebook', 'desktop_computer', 'punchers', 'desk_lamp', 'tape_dispenser',
               'projector', 'calculator', 'file_cabinet', 'back_pack', 'stapler', 'ring_binder',
               'trash_can', 'printer', 'bike', 'mug', 'scissors', 'bike_helmet', 'mouse', 'bookcase',
               'pen', 'bottle', 'keyboard', 'phone', 'ruler', 'headphones', 'speaker', 'letter_tray',
               'monitor', 'mobile_phone', 'desk_chair', 'laptop_computer']

    jitter = transforms.Compose(
        [
            transforms.Resize((300, 300)),
            transforms.ColorJitter(brightness=.5, hue=.3,
                                   contrast=.3, saturation=.3),
            transforms.ToTensor()
        ]
    )
    
    for c in tqdm(classes):
        item_A = glob(f"{root}/{views_mapping['A']}/{c}/*.jpg")
        item_D = glob(f"{root}/{views_mapping['D']}/{c}/*.jpg")
        item_W = glob(f"{root}/{views_mapping['W']}/{c}/*.jpg")
        max_num = max(len(item_A), len(item_D), len(item_W))

        padding_images(jitter, item_A, max_num)
        padding_images(jitter, item_D, max_num)
        padding_images(jitter, item_W, max_num)
    
    A_path = []
    D_path = []
    W_path = []
    targets = []

    # split into train set and test set.    
    for idx, c in enumerate(classes):
        item_A = glob(f"{root}/{views_mapping['A']}/{c}/*.jpg")
        item_D = glob(f"{root}/{views_mapping['D']}/{c}/*.jpg")
        item_W = glob(f"{root}/{views_mapping['W']}/{c}/*.jpg")
        
        A_path += [p[len(root):] for p in item_A]
        D_path += [p[len(root):] for p in item_D]
        W_path += [p[len(root):] for p in item_W]
        targets += ([idx] * len(item_A))
        
    X = np.c_[[A_path, D_path, W_path]].T
    # print(len(X))
    Y = np.array(targets)
    
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    
    train = []
    for (a, d, w), y in zip(X_train, y_train):
        train.append((a, d, w, int(y)))
        
    test = []
    for (a, d, w), y in zip(X_test, y_test):
        test.append((a, d, w, int(y)))
        
    json.dump(train, open(f'{root}/train.json', 'w'))
    json.dump(test, open(f'{root}/test.json', 'w'))

# -------------------------------------------------------------------------------
#                      Dataset Area.
# -------------------------------------------------------------------------------


class EdgeMNISTDataset(torchvision.datasets.MNIST):
    """
    """

    def __init__(self,
                 root,
                 train=True,
                 transform=None,
                 target_transform=None,
                 download=False,
                 views=None) -> None:
        super().__init__(root, train, transform, target_transform, download)
        self.to_tensor = transforms.ToTensor()

    def __getitem__(self, idx):

        img = self.data[idx]
        img = Image.fromarray(img.numpy(), mode='L')

        # original-view transforms
        view0 = img
        # edge-view transforms
        view1 = edge_transformation(img)
        if self.transform:
            view0 = self.transform(view0)
            view1 = self.transform(view1)

        return [view0, view1], self.targets[idx]


class EdgeFMNISTDataset(torchvision.datasets.FashionMNIST):

    def __init__(self, root: str, train: bool = True,
                 transform=None,
                 target_transform=None, download: bool = False, views=None) -> None:
        super().__init__(root, train, transform, target_transform, download)
        self.to_tensor = transforms.ToTensor()

    def __getitem__(self, idx):
        img = self.data[idx]
        img = Image.fromarray(img.numpy(), mode='L')

        # original-view transforms
        view0 = img
        # edge-view transforms
        view1 = edge_transformation(img)
        if self.transform:
            view0 = self.transform(view0)
            view1 = self.transform(view1)

        return [view0, view1], self.targets[idx]


class COIL20Dataset(Dataset):

    def __init__(self, root: str, train: bool = True,
                 transform=None,
                 target_transform=None, download: bool = False, views=2) -> None:

        super().__init__()
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.classes = list(range(20))
        self.train = train
        self.views = views
        self.to_pil = transforms.ToPILImage()
        X_train, X_test, y_train, y_test = coil(
            self.root, n_objs=20, n_views=self.views)
        if self.train:
            self.data = X_train
            self.targets = torch.from_numpy(y_train).long()
        else:
            self.data = X_test
            self.targets = torch.from_numpy(y_test).long()

    def __getitem__(self, index):
        views = [np.transpose(self.data[view, index, :], (1, 2, 0))
                 for view in range(self.views)]
        target = self.targets[index]

        views = [self.to_pil(v) for v in views]

        if self.transform:
            views = [self.transform(x) for x in views]

        if self.target_transform:
            target = self.target_transform(target)

        return views, target

    def __len__(self) -> int:
        return self.data.shape[1]
    
    
class COIL100Dataset(Dataset):
    
    def __init__(self, root: str, train: bool = True,
                 transform=None,
                 target_transform=None, download: bool = False, views=2) -> None:

        super().__init__()
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.classes = list(range(100))
        self.train = train
        self.views = views
        self.to_pil = transforms.ToPILImage()
        X_train, X_test, y_train, y_test = coil(
            self.root, n_objs=100, n_views=self.views)
        if self.train:
            self.data = X_train
            self.targets = torch.from_numpy(y_train).long()
        else:
            self.data = X_test
            self.targets = torch.from_numpy(y_test).long()

    def __getitem__(self, index):
        views = [np.transpose(self.data[view, index, :], (1, 2, 0))
                 for view in range(self.views)]
        target = self.targets[index]

        views = [self.to_pil(v) for v in views]

        if self.transform:
            views = [self.transform(x) for x in views]

        if self.target_transform:
            target = self.target_transform(target)

        return views, target

    def __len__(self) -> int:
        return self.data.shape[1]



class Office31(Dataset):
    """
    Before use our Office31, you should firstly run the `align_office31` function.
    After that, you will get the alignment dataset, train.json, and test.json files.
    Stats:
        Totoal number: (2817, 3) (2817,)
        Train set: (2253, 3) (2253, )
        Test set: (564, 3) (564, )
    """

    views_mapping = {
        'A': 'amazon/images',
        'D': 'dslr/images',
        'W': 'webcam/images'
    }

    classes = ['paper_notebook', 'desktop_computer', 'punchers', 'desk_lamp', 'tape_dispenser',
               'projector', 'calculator', 'file_cabinet', 'back_pack', 'stapler', 'ring_binder',
               'trash_can', 'printer', 'bike', 'mug', 'scissors', 'bike_helmet', 'mouse', 'bookcase',
               'pen', 'bottle', 'keyboard', 'phone', 'ruler', 'headphones', 'speaker', 'letter_tray',
               'monitor', 'mobile_phone', 'desk_chair', 'laptop_computer']

    def __init__(self, root='./data/Office31', train: bool = True,
                 transform=None, target_transform=None, download: bool = False, views=3) -> None:
        super().__init__()
        self.root = root
        self.transform = transform
        self.load_image_path(train)
        self.views = views

    def load_image_path(self, train):
        import json
        if train:
            self.data = json.load(open(os.path.join(self.root, 'train.json')))
        else:
            self.data = json.load(open(os.path.join(self.root, 'test.json')))

    def __getitem__(self, index):
        a, d, w, target = self.data[index]
        view0 = pil_loader(os.path.join(self.root, a[1:]))
        view1 = pil_loader(os.path.join(self.root, d[1:]))
        view2 = pil_loader(os.path.join(self.root, w[1:]))
        target = torch.tensor(target).long()

        if self.transform:
            view0 = self.transform(view0)
            view1 = self.transform(view1)
            view2 = self.transform(view2)

        return [view0, view1, view2], target

    def __len__(self):
        return len(self.data)



class WikipediaFeatureDataset(Dataset):
    def __init__(self, mat_file_path, mode='train', train_ratio=0.7, random_seed=42):
        """
        根据 wiki_2_view 数据集定制的 PyTorch Dataset
        :param mat_file_path: .mat 文件的路径
        :param mode: 'train' 或 'test'，决定返回训练集还是测试集
        :param train_ratio: 训练集所占比例，默认 0.7 (即 7:3 划分)
        :param random_seed: 随机种子，确保 train 和 test 划分的一致性
        """
        super().__init__()

        assert mode in ['train', 'test'], "mode 参数必须是 'train' 或 'test'"

        print(f"Loading wiki_2_view dataset via scipy.io from: {mat_file_path} (Mode: {mode})...")
        data = sio.loadmat(mat_file_path)

        # 1. 提取数据并转换基础类型
        def to_dense_if_sparse(x):
            if hasattr(x, 'toarray'):
                return x.toarray()
            return x

        X1 = to_dense_if_sparse(data['Img']).astype(np.float32)
        X2 = to_dense_if_sparse(data['Txt']).astype(np.float32)

        # 2. 标签处理：展平、转整型、并确保从 0 开始索引
        Label = to_dense_if_sparse(data['label']).flatten().astype(int)
        if np.min(Label) > 0:
            Label = Label - np.min(Label)

        # 3. 特征归一化：全局使用 MinMaxScaler 将特征缩放到 [0, 1]
        mm = MinMaxScaler()
        X1 = mm.fit_transform(X1)
        X2 = mm.fit_transform(X2)

        # 4. 划分训练集和测试集 (7:3)
        num_samples = len(Label)
        indices = np.arange(num_samples)

        # 设定固定随机种子并打乱索引，确保 train 和 test 的划分是互斥且一致的
        np.random.seed(random_seed)
        np.random.shuffle(indices)

        split_idx = int(num_samples * train_ratio)

        if mode == 'train':
            selected_indices = indices[:split_idx]
            print(f"--> 构建训练集: 选用 {len(selected_indices)} 个样本")
        else:
            selected_indices = indices[split_idx:]
            print(f"--> 构建测试集: 选用 {len(selected_indices)} 个样本")

        # 根据选中的索引切片数据
        X1_selected = X1[selected_indices]
        X2_selected = X2[selected_indices]
        Label_selected = Label[selected_indices]

        # 5. 转换为 PyTorch Tensor 存储
        self.image_features = torch.tensor(X1_selected, dtype=torch.float32)
        self.text_features = torch.tensor(X2_selected, dtype=torch.float32)
        self.labels = torch.tensor(Label_selected, dtype=torch.long)

        # 完整性校验
        assert len(self.image_features) == len(self.text_features) == len(self.labels), \
            "数据对齐失败！请检查切片后的维度。"

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        """
        返回单个样本的字典
        """
        return {
            'views': [self.image_features[idx], self.text_features[idx]],
            'label': self.labels[idx]
        }


class CCVFeatureDataset(Dataset):
    def __init__(self, mat_file_path, mode='train', train_ratio=0.7, random_seed=42):
        """
        根据 CCV (3 视图) 数据集定制的 PyTorch Dataset
        :param mat_file_path: .mat 文件的路径
        :param mode: 'train' 或 'test'
        :param train_ratio: 训练集所占比例，默认 0.7
        :param random_seed: 随机种子，确保 train 和 test 划分的一致性
        """
        super().__init__()

        assert mode in ['train', 'test'], "mode 参数必须是 'train' 或 'test'"

        print(f"Loading CCV dataset via scipy.io from: {mat_file_path} (Mode: {mode})...")

        # 考虑到 CCV 数据集较大，如果保存的是 -v7.3 格式的 mat，可能需要 h5py 读取。
        # 如果报错，请将 sio.loadmat 替换为 h5py.File(mat_file_path, 'r') 并调整读取逻辑。
        try:
            data = sio.loadmat(mat_file_path)
        except NotImplementedError:
            import h5py
            print("检测到 v7.3 格式的 mat 文件，切换至 h5py 解析...")
            data = h5py.File(mat_file_path, 'r')
            # h5py 读取的数据形状可能是转置的，需要用 [()].T 获取
            data = {k: data[k][()].T for k in ['X1', 'X2', 'X3', 'Y']}

        # 1. 提取数据并处理可能的稀疏矩阵
        def to_dense_if_sparse(x):
            if hasattr(x, 'toarray'):
                return x.toarray()
            return x

        X1 = to_dense_if_sparse(data['X1']).astype(np.float32)
        X2 = to_dense_if_sparse(data['X2']).astype(np.float32)
        X3 = to_dense_if_sparse(data['X3']).astype(np.float32)

        # 2. 标签处理：展平、转整型、并确保从 0 开始索引
        Label = to_dense_if_sparse(data['Y']).flatten().astype(int)
        if np.min(Label) > 0:
            Label = Label - np.min(Label)

        # 3. 特征归一化 (使用 MinMaxScaler 将特征缩放到 [0, 1])
        print("  正在进行特征归一化 (StandardScaler)...")
        scaler = StandardScaler()
        X1 = scaler.fit_transform(X1)
        X2 = scaler.fit_transform(X2)
        X3 = scaler.fit_transform(X3)

        # 4. 划分训练集和测试集
        num_samples = len(Label)
        indices = np.arange(num_samples)

        # 设定固定随机种子并打乱索引
        np.random.seed(random_seed)
        np.random.shuffle(indices)

        split_idx = int(num_samples * train_ratio)

        if mode == 'train':
            selected_indices = indices[:split_idx]
            print(f"--> 构建训练集: 选用 {len(selected_indices)} 个样本")
        else:
            selected_indices = indices[split_idx:]
            print(f"--> 构建测试集: 选用 {len(selected_indices)} 个样本")

        # 5. 转换为 PyTorch Tensor 存储
        self.view1_features = torch.tensor(X1[selected_indices], dtype=torch.float32)
        self.view2_features = torch.tensor(X2[selected_indices], dtype=torch.float32)
        self.view3_features = torch.tensor(X3[selected_indices], dtype=torch.float32)
        self.labels = torch.tensor(Label[selected_indices], dtype=torch.long)

        # 完整性校验
        assert len(self.view1_features) == len(self.view2_features) == len(self.view3_features) == len(self.labels), \
            "数据对齐失败！请检查源数据特征行数是否一致。"

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        """
        返回字典形式，完美适配多视图列表循环 Xs = batch['views']
        """
        return {
            'views': [
                self.view1_features[idx],
                self.view2_features[idx],
                self.view3_features[idx]
            ],
            'label': self.labels[idx]
        }



__dataset_dict = {
    'EdgeMnist': EdgeMNISTDataset,
    'FashionMnist': EdgeFMNISTDataset,
    'coil-20': COIL20Dataset,
    'coil-100': COIL100Dataset,
    'office-31': Office31,
}


def get_train_dataset(args, transform):
    data_class = __dataset_dict.get(args.dataset.name, None)
    if data_class is None:
        raise ValueError("Dataset name error.")
    train_set = data_class(root=args.dataset.root, train=True,
                            transform=transform, download=True, views=args.views)
    print(len(train_set))
    return train_set


def get_val_dataset(args, transform):
    data_class = __dataset_dict.get(args.dataset.name, None)
    if data_class is None:
        raise ValueError("Dataset name error.")
    val_set = data_class(root=args.dataset.root, train=False,
                         transform=transform, views=args.views)

    return val_set



if __name__ == '__main__':

    import skimage.measure
    import torch
    import torchvision.models as models
    import torchvision.transforms as transforms
    from torch.utils.data import DataLoader
    import numpy as np


    def calculate_multiview_semantic_entropy(dataset, device='cuda', num_samples=1000):
        """
        适配任意视图数量的语义谱熵评估器
        """
        # 1. 语义特征提取器 (ResNet18)
        model = models.resnet18(pretrained=True).eval().to(device)
        feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])

        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        # 初始化一个列表，存放每个视图的特征列表
        num_views = dataset.views
        view_feats_all = [[] for _ in range(num_views)]

        def prepare_image(view_tensor):
            # 扩展单/多通道到 3 通道: (B, C, H, W) -> (B, 3, H, W)
            # 如果是单通道(灰度)，重复三次；如果是3通道，直接用
            if view_tensor.size(1) == 1:
                view_tensor = view_tensor.repeat(1, 3, 1, 1)
            # ResNet 要求输入 224x224 (为了保证语义特征的稳定性，建议 Resize)
            return torch.nn.functional.interpolate(view_tensor, size=(224, 224))

        print(f"正在从 {num_samples} 个样本提取 {num_views} 个视图的语义特征...")

        with torch.no_grad():
            count = 0
            for batch_views, _ in loader:
                # batch_views 是一个列表 [v0, v1, v2, ...]
                for i in range(num_views):
                    feat = feature_extractor(prepare_image(batch_views[i].to(device))).squeeze()
                    view_feats_all[i].append(feat)

                count += batch_views[0].size(0)
                if count >= num_samples:
                    break


        # 2. 计算谱熵函数
        def compute_spectral_entropy(features_list):
            F = torch.cat(features_list, dim=0)
            F = F - F.mean(dim=0, keepdim=True)
            cov = (F.T @ F) / (F.size(0) - 1)
            eigvals = torch.linalg.eigvalsh(cov)
            eigvals = torch.clamp(eigvals, min=1e-8)
            p = eigvals / eigvals.sum()
            entropy = -torch.sum(p * torch.log2(p + 1e-12))
            return entropy.item()

        # 3. 结果汇总
        print("\n" + "=" * 50)
        print(f"多视图语义谱熵评估结果:")
        view_entropies = []
        for i in range(num_views):
            ent = compute_spectral_entropy(view_feats_all[i])
            view_entropies.append(ent)
            print(f" - View {i}: {ent:.4f} bits")

        # 推荐主视图 (熵最高的通常具有最丰富的空间结构特征)
        best_view = np.argmax(view_entropies)
        print(f"\n🥇 推荐主视图 (Primary View): View {best_view}")
        print("=" * 50)
        return view_entropies


    # 假设你已经导入了 EdgeMNISTDataset 及相关 transform

    def evaluate_image_views(dataset, num_samples=10000, device='cuda'):
        """
        评估图像数据集中不同视图的信息量 (总方差与谱熵)
        :param dataset: 你的多视图 Dataset 实例
        :param num_samples: 用于评估的样本数 (不用全跑，一万张足够无偏估计了)
        """
        print(f"正在抽取 {num_samples} 个样本进行评估...")

        loader = DataLoader(dataset, batch_size=512, shuffle=True, drop_last=False)

        view0_list = []
        view1_list = []

        # 1. 收集并展平图像
        collected = 0
        with torch.no_grad():
            for batch_views, _ in loader:
                # batch_views 是 [view0, view1]
                # 将 (B, 1, 28, 28) 展平为 (B, 784)
                v0_flat = batch_views[0].view(batch_views[0].size(0), -1).to(device)
                v1_flat = batch_views[1].view(batch_views[1].size(0), -1).to(device)

                view0_list.append(v0_flat)
                view1_list.append(v1_flat)

                collected += v0_flat.size(0)
                if collected >= num_samples:
                    break

        # 拼成完整的矩阵，大小约为 (10000, 784)
        V0_matrix = torch.cat(view0_list, dim=0)[:num_samples]
        V1_matrix = torch.cat(view1_list, dim=0)[:num_samples]

        views_data = {
            'View 0 (Original)': V0_matrix,
            'View 1 (Edge)': V1_matrix
        }

        results = {}

        # 2. 计算方差与谱熵
        for view_name, X in views_data.items():
            N, D = X.shape

            # 中心化 (按列求均值并减去)
            X_centered = X - X.mean(dim=0, keepdim=True)

            # 计算协方差矩阵 (因为 D=784 通常小于 N=10000，计算 DxD 的协方差最快)
            # 如果是极高分辨率图像(D很大)，这里要改成求 NxN 的 Gram 矩阵
            cov_mat = (X_centered.T @ X_centered) / (N - 1)

            # 对称矩阵求特征值 (eigh 比 eig 更稳)
            eigenvalues = torch.linalg.eigvalsh(cov_mat)

            # 过滤极小的负数噪声
            eigenvalues = torch.clamp(eigenvalues, min=1e-8)

            # 计算总方差
            total_variance = eigenvalues.sum().item()

            # 计算谱熵 (Spectral Entropy)
            # 将特征值转化为能量分布概率 p
            p = eigenvalues / total_variance
            spectral_entropy = -torch.sum(p * torch.log(p)).item()

            results[view_name] = {
                'Total Variance': total_variance,
                'Spectral Entropy': spectral_entropy
            }

            print(f"[{view_name}] -> 总方差: {total_variance:.4f} | 谱熵: {spectral_entropy:.4f}")

        print("\n" + "=" * 50)
        best_var = max(results, key=lambda k: results[k]['Total Variance'])
        best_ent = max(results, key=lambda k: results[k]['Spectral Entropy'])

        print(f" 基于【总方差】推荐的主视图: {best_var}")
        print(f" 基于【谱熵】推荐的主视图: {best_ent}")
        print("=" * 50)


    def compare_shannon_entropy(dataset, num_samples=1000):
        """
        对比多视图数据集的平均图像香农熵
        """
        loader = DataLoader(dataset, batch_size=1, shuffle=True)

        entropy_v0_list = []
        entropy_v1_list = []

        print(f"正在抽取 {num_samples} 个样本计算图像香农熵...")

        for i, (views, _) in enumerate(loader):
            if i >= num_samples:
                break

            # views[0] 和 views[1] 的 shape 都是 (1, 1, H, W)
            # 转成 numpy 数组以便计算
            v0_np = views[0].squeeze().numpy() * 255.0  # 假设之前 ToTensor 到了 0-1，还原回 0-255
            v1_np = views[1].squeeze().numpy() * 255.0

            # 将浮点转回整型灰度
            v0_np = v0_np.astype(np.uint8)
            v1_np = v1_np.astype(np.uint8)

            # 使用 skimage 计算
            entropy_v0_list.append(skimage.measure.shannon_entropy(v0_np))
            entropy_v1_list.append(skimage.measure.shannon_entropy(v1_np))

        mean_ent_v0 = np.mean(entropy_v0_list)
        mean_ent_v1 = np.mean(entropy_v1_list)

        print("\n" + "=" * 50)
        print(f"View 0 (原图) 平均香农熵: {mean_ent_v0:.4f} bits/pixel")
        print(f"View 1 (边缘图) 平均香农熵: {mean_ent_v1:.4f} bits/pixel")
        print("=" * 50)

        if mean_ent_v0 > mean_ent_v1:
            print("💡 结论：View 0 (原图) 包含更丰富的灰度信息，建议作为主视图 (Primary View)。")
        else:
            print("💡 结论：View 1 (边缘图) 包含更丰富的灰度信息，建议作为主视图 (Primary View)。")


    # 使用示例：
    transform = transforms.Compose([transforms.ToTensor()])
    # dataset = EdgeMNISTDataset(root='/media/lh/sundata/oym/MyData', train=True, transform=transform, download=True)
    # dataset = EdgeFMNISTDataset(root='/media/lh/sundata/oym/MyData', train=True, transform=transform, download=True)
    # dataset = COIL20Dataset(root='/media/lh/sundata/oym/MyData', train=True, transform=transform, download=True, views=3)
    # dataset = COIL100Dataset(root='/media/lh/sundata/oym/MyData', train=True, transform=transform, download=True, views=3)
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),  # 强制统一大小
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 建议加上归一化
    ])
    dataset = Office31(root='/media/lh/sundata/oym/MyData/OFFICE31', train=True, transform=data_transform, download=True, views=3)

    # evaluate_image_views(dataset, num_samples=60000, device=torch.device('cuda'))
    # compare_shannon_entropy(dataset, num_samples=60000)
    calculate_multiview_semantic_entropy(dataset, num_samples=2000)
    
    
