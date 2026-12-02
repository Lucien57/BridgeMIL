import torch


def load_model(model_params, config, n_class, n_channels, n_times, logger, device,
               class_weights=None):
    del logger
    name = model_params['name']

    if name == 'EEGNet':
        from models.EEGNet import EEGNet
        model = EEGNet(
            n_classes=n_class,
            Chans=n_channels,
            Samples=n_times,
            kernLenght=model_params['kernLenght'],
            F1=model_params['F1'],
            D=model_params['D'],
            F2=model_params['F2'],
            dropoutRate=model_params['dropoutRate'],
            norm_rate=model_params['norm_rate'],
        )
    elif name == 'Conformer':
        from models.Conformer import Conformer
        model = Conformer(
            args=model_params,
            emb_size=model_params['emb_size'],
            depth=model_params['depth'],
            chn=n_channels,
            n_classes=n_class,
            n_times=n_times,
            num_heads=model_params.get('num_heads', 10),
            dropout=model_params['dropout'],
            drop_p=model_params['drop_p'],
            forward_drop_p=model_params['forward_drop_p'],
        )
    elif name == 'MTDNet':
        from models.MTDNet import MTDNet
        model = MTDNet(
            in_nch=n_channels,
            first_layer_ch=model_params['first_layer_ch'],
            lstm_nch=model_params['lstm_nch'],
            post_lin_weights=model_params['post_lin_weights'],
            out_nch=n_class,
        )
    elif name == 'DSAINet':
        from models.DSAINet import DSAINet
        model = DSAINet(
            n_classes=n_class,
            Chans=n_channels,
            Samples=n_times,
            emb_size=model_params['emb_size'],
            heads=model_params['heads'],
            attn_depth=model_params['attn_depth'],
            attn_dropout=model_params['attn_dropout'],
            eeg1_f1=model_params['eeg1_f1'],
            eeg1_kernel_size=model_params['eeg1_kernel_size'],
            eeg1_D=model_params['eeg1_D'],
            eeg1_pooling_size1=model_params['eeg1_pooling_size1'],
            eeg1_pooling_size2=model_params['eeg1_pooling_size2'],
            eeg1_dropout_rate=model_params['eeg1_dropout_rate'],
            branch_1_kernels=model_params['branch_1_kernels'],
            branch_2_kernels=model_params['branch_2_kernels'],
            conv_expansion=model_params['conv_expansion'],
            conv_dropout=model_params['conv_dropout'],
            self_ffn_expansion=model_params['self_ffn_expansion'],
            cross_ffn_expansion=model_params['cross_ffn_expansion'],
            big_residual=model_params['big_residual'],
            big_residual_learnable=model_params['big_residual_learnable'],
            cls_dropout=model_params['cls_dropout'],
        )
    elif name == 'LCADNet':
        from models.LCADNet import LCADNet
        model = LCADNet(
            n_classes=n_class,
            n_channels=n_channels,
            n_times=n_times,
            dropout=model_params.get('dropout', 0.0),
            conv1_out=model_params.get('conv1_out', 20),
            conv2_out=model_params.get('conv2_out', 10),
            conv_kernel=tuple(model_params.get('conv_kernel', [3, 3])),
            pool_kernel=tuple(model_params.get('pool_kernel', [2, 21])),
        )
    else:
        raise ValueError(f'Unsupported model {name!r}.')

    model = model.to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['train']['lr'],
        weight_decay=config['train']['weight_decay'],
    )
    return model, criterion, optimizer


def build_model(model_params, n_class, n_channels, n_times, device):
    config = {'train': {'lr': 1e-3, 'weight_decay': 0.0}}
    model, _, _ = load_model(
        model_params, config, n_class, n_channels, n_times, None, device
    )
    return model
