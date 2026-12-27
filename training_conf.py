training_conf_rf = {
            'd_input': 50,
            'n_train': 100,
            'n_test': 500,
            'm_teacher': 1,
            'zero_teacher': True,
            'm_student': 5000,
            'n_iters': 1000000,
            'n_rounds': 50,
            'ntk_init': False,
            'step_size': 1,
            'weight_decay': 0.00001,
            'threshold': 0.01,
            'random_feature': True,
            'tangent_kernel': False
        }

training_conf_nt = {
            'd_input': 50,
            'n_train': 100,
            'n_test': 1000,
            'm_teacher': 1,
            'zero_teacher': True,
            'm_student': 10000,
            'n_iters': 1000000,
            'n_rounds': 20,
            'ntk_init': True,
            'step_size': 0.01,
            'weight_decay': 0.01,
            'threshold': 0.01,
            'random_feature': False,
            'tangent_kernel': True
        }

training_conf_full = {
            'd_input': 50,
            'n_train': 50,
            'n_test': 1000,
            'm_teacher': 1,
            'zero_teacher': True,
            'm_student': 1000,
            'n_iters': 1000000,
            'n_rounds': 20,
            'ntk_init': True,
            'step_size': 0.0001,
            'weight_decay': 0.1,
            'threshold': 0.01,
            'random_feature': False,
            'tangent_kernel': False
        }