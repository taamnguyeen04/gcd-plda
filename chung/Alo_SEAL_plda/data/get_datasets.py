from copy import deepcopy
import inspect
import os
import pickle

import numpy as np

from config import osr_split_dir
from data.cifar import get_cifar_10_datasets, get_cifar_100_datasets
from data.cub import get_cub_datasets
from data.data_utils import MergedDataset
from data.fgvc_aircraft import get_aircraft_datasets
from data.herbarium_19 import get_herbarium_datasets
from data.imagenet import get_imagenet_100_datasets, get_imagenet_1k_datasets
from data.pets import get_pets_datasets
from data.rp2k import get_rp2k_datasets
from data.stanford_cars import get_scars_datasets

from birds_category import get_order_family_target_np as get_birds_order_family_target
from aircraft_category import get_order_family_target_np as get_aircraft_order_family_target
from cars_category import get_order_family_target_np as get_cars_order_family_target


get_dataset_funcs = {
    'cifar10': get_cifar_10_datasets,
    'cifar100': get_cifar_100_datasets,
    'imagenet_100': get_imagenet_100_datasets,
    'imagenet_1k': get_imagenet_1k_datasets,
    'herbarium_19': get_herbarium_datasets,
    'cub': get_cub_datasets,
    'aircraft': get_aircraft_datasets,
    'scars': get_scars_datasets,
    'rp2k': get_rp2k_datasets,
    'pets': get_pets_datasets,
}


def _call_dataset_func(get_dataset_f, dataset_name, train_transform, test_transform, args):
    dataset_kwargs = dict(
        train_transform=train_transform,
        test_transform=test_transform,
        train_classes=args.train_classes,
        prop_train_labels=args.prop_train_labels,
        split_train_val=False,
    )
    sig_params = inspect.signature(get_dataset_f).parameters
    if 'imb_ratio' in sig_params:
        dataset_kwargs['imb_ratio'] = getattr(args, 'imb_ratio', None)
    elif getattr(args, 'imb_ratio', None) is not None:
        raise ValueError(
            f"--imb_ratio {args.imb_ratio} is not supported for dataset '{dataset_name}' in this repo "
            f"(only cub, scars, aircraft, and imagenet_100 support LT splits via get_datasets; "
            f"cifar100 uses _build_cifar100_lt_datasets in sowf_a6000/train_seal_sowf.py)."
        )
    return get_dataset_f(**dataset_kwargs)


def get_datasets(dataset_name, train_transform, test_transform, args):
    """Unified dataset builder matching BaCon / SimGCD / Alo_SelEx (supports --imb_ratio)."""
    if dataset_name not in get_dataset_funcs:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choices: {sorted(get_dataset_funcs)}")

    datasets = _call_dataset_func(get_dataset_funcs[dataset_name], dataset_name, train_transform, test_transform, args)

    target_transform_dict = {
        cls: i for i, cls in enumerate(list(args.train_classes) + list(args.unlabeled_classes))
    }
    target_transform = lambda x: target_transform_dict[x]

    for ds in datasets.values():
        if ds is not None:
            ds.target_transform = target_transform

    train_dataset = MergedDataset(
        labelled_dataset=deepcopy(datasets['train_labelled']),
        unlabelled_dataset=deepcopy(datasets['train_unlabelled']),
    )
    test_dataset = datasets['test']
    unlabelled_train_examples_test = deepcopy(datasets['train_unlabelled'])
    unlabelled_train_examples_test.transform = test_transform

    return train_dataset, test_dataset, unlabelled_train_examples_test, datasets


def get_datasets_v2(dataset_name, train_transform, test_transform, args):
    """Original SEAL dataset builder (preserves raw class IDs for taxonomy lookup)."""
    if dataset_name not in get_dataset_funcs:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choices: {sorted(get_dataset_funcs)}")

    datasets = _call_dataset_func(get_dataset_funcs[dataset_name], dataset_name, train_transform, test_transform, args)

    train_dataset = MergedDataset(
        labelled_dataset=deepcopy(datasets['train_labelled']),
        unlabelled_dataset=deepcopy(datasets['train_unlabelled']),
    )
    test_dataset = datasets['test']
    unlabelled_train_examples_test = deepcopy(datasets['train_unlabelled'])
    unlabelled_train_examples_test.transform = test_transform

    labelled_train_examples_test = deepcopy(datasets['train_labelled'])
    labelled_train_examples_test.transform = test_transform

    train_dataset_test = MergedDataset(
        labelled_dataset=labelled_train_examples_test,
        unlabelled_dataset=unlabelled_train_examples_test,
    )
    train_dataset_test.transform = test_transform

    return train_dataset, test_dataset, unlabelled_train_examples_test, datasets, train_dataset_test, labelled_train_examples_test


def get_class_splits(args):
    if args.dataset_name in ('scars', 'cub', 'aircraft', 'cub_order', 'cub_family',
                             'aircraft_order', 'aircraft_family', 'scars_order', 'cub_aug'):
        use_ssb_splits = bool(getattr(args, 'use_ssb_splits', False))
    else:
        use_ssb_splits = False

    imb_ratio = getattr(args, 'imb_ratio', None)

    if args.dataset_name == 'cifar10':
        args.image_size = 32
        args.train_classes = range(5)
        args.unlabeled_classes = range(5, 10)

    elif args.dataset_name == 'cifar100':
        args.image_size = 32
        args.train_classes = range(80)
        args.unlabeled_classes = range(80, 100)

    elif args.dataset_name == 'herbarium_19':
        args.image_size = 224
        herb_path_splits = os.path.join(osr_split_dir, 'herbarium_19_class_splits.pkl')
        with open(herb_path_splits, 'rb') as handle:
            class_splits = pickle.load(handle)
        args.train_classes = class_splits['Old']
        args.unlabeled_classes = class_splits['New']

    elif args.dataset_name == 'imagenet_100':
        args.image_size = 224
        args.train_classes = range(50)
        args.unlabeled_classes = range(50, 100)

    elif args.dataset_name == 'imagenet_1k':
        args.image_size = 224
        args.train_classes = range(500)
        args.unlabeled_classes = range(500, 1000)

    elif args.dataset_name == 'rp2k':
        args.image_size = 224
        if imb_ratio is not None:
            raise ValueError('RP2k is naturally imbalanced; run with --imb_ratio None.')
        try:
            from data.rp2k import get_rp2k_default_splits
            args.train_classes, args.unlabeled_classes = get_rp2k_default_splits()
        except (ImportError, FileNotFoundError, ValueError) as e:
            print(f'[rp2k] WARN: could not read dynamic split ({type(e).__name__}: {e}); fallback 1116/2233.')
            args.train_classes = range(1116)
            args.unlabeled_classes = range(1116, 2233)

    elif 'scars' in args.dataset_name:
        args.image_size = 224
        if args.dataset_name == 'scars' and imb_ratio is not None:
            # LT split carries its own known/novel assignment; takes precedence over SSB.
            from data.stanford_cars import get_scars_imb_class_splits
            args.train_classes, args.unlabeled_classes = get_scars_imb_class_splits(imb_ratio)
        elif use_ssb_splits:
            split_path = os.path.join(osr_split_dir, 'scars_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)
            if args.dataset_name == 'scars':
                args.train_classes = class_info['known_classes']
                open_set_classes = class_info['unknown_classes']
                args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']
            elif args.dataset_name == 'scars_order':
                train_species = class_info['known_classes']
                train_order = get_cars_order_family_target(list(train_species))
                args.train_classes = [i - 1 for i in list(train_order)]
                args.unlabeled_classes = [i for i in range(9) if i not in args.train_classes]
        else:
            args.train_classes = range(98)
            args.unlabeled_classes = range(98, 196)

    elif 'aircraft' in args.dataset_name:
        args.image_size = 224
        if args.dataset_name == 'aircraft' and imb_ratio is not None:
            from data.fgvc_aircraft import get_aircraft_imb_class_splits
            args.train_classes, args.unlabeled_classes = get_aircraft_imb_class_splits(imb_ratio)
        elif use_ssb_splits:
            split_path = os.path.join(osr_split_dir, 'aircraft_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)
            if args.dataset_name == 'aircraft':
                args.train_classes = class_info['known_classes']
                open_set_classes = class_info['unknown_classes']
                args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']
            elif args.dataset_name == 'aircraft_family':
                train_species = class_info['known_classes']
                _, train_family = get_aircraft_order_family_target(np.array(train_species))
                args.train_classes = list(train_family)
                args.unlabeled_classes = [i for i in range(70) if i not in args.train_classes]
            elif args.dataset_name == 'aircraft_order':
                train_species = class_info['known_classes']
                train_order, _ = get_aircraft_order_family_target(np.array(train_species))
                args.train_classes = list(train_order)
                args.unlabeled_classes = [i for i in range(30) if i not in args.train_classes]
        else:
            args.train_classes = range(50)
            args.unlabeled_classes = range(50, 100)

    elif 'cub' in args.dataset_name:
        args.image_size = 224
        if args.dataset_name == 'cub' and imb_ratio is not None:
            from data.cub import get_cub_imb_class_splits
            args.train_classes, args.unlabeled_classes = get_cub_imb_class_splits(imb_ratio)
        elif use_ssb_splits:
            split_path = os.path.join(osr_split_dir, 'cub_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)
            if args.dataset_name in ('cub', 'cub_aug'):
                args.train_classes = class_info['known_classes']
                open_set_classes = class_info['unknown_classes']
                args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']
            elif args.dataset_name == 'cub_family':
                train_species = class_info['known_classes']
                _, train_family = get_birds_order_family_target(np.array(train_species))
                args.train_classes = [i - 1 for i in list(train_family)]
                args.unlabeled_classes = [i for i in range(38) if i not in args.train_classes]
            elif args.dataset_name == 'cub_order':
                train_species = class_info['known_classes']
                train_order, _ = get_birds_order_family_target(np.array(train_species))
                args.train_classes = [i - 1 for i in list(train_order)]
                args.unlabeled_classes = [i for i in range(13) if i not in args.train_classes]
        else:
            args.train_classes = range(100)
            args.unlabeled_classes = range(100, 200)

    elif args.dataset_name == 'sdogs':
        args.image_size = 224
        args.train_classes = range(60)
        args.unlabeled_classes = range(60, 120)

    elif args.dataset_name == 'pets':
        args.image_size = 224
        args.train_classes = range(19)
        args.unlabeled_classes = range(19, 37)

    elif args.dataset_name == 'rpc':
        args.image_size = 224
        args.train_classes = range(100)
        args.unlabeled_classes = range(100, 200)

    else:
        raise NotImplementedError(f"Unknown dataset_name: {args.dataset_name}")

    return args
