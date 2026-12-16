"""User-level DiffRec adaptation for ReChorus; only training history is input."""
import ast
import numpy as np
import scipy.sparse as sp
import torch
from models.BaseModel import GeneralModel
from models.general.diffrec_core.DNN import DNN
from models.general.diffrec_core.diffusion import Diffusion


class DiffRec(GeneralModel):
    reader, runner = 'BaseReader', 'CourseRunner'
    extra_log_args = ['dims', 'steps', 'noise_scale']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--dims', default='[200,600]')
        parser.add_argument('--emb_size', type=int, default=10)
        parser.add_argument('--steps', type=int, default=10)
        parser.add_argument('--noise_scale', type=float, default=.01)
        parser.add_argument('--noise_min', type=float, default=.0005)
        parser.add_argument('--noise_max', type=float, default=.005)
        parser.add_argument('--sampling_steps', type=int, default=0)
        parser.add_argument('--sampling', choices=['importance', 'uniform'], default='importance')
        parser.add_argument('--mean_type',choices=['x0','eps'],default='x0')
        parser.add_argument('--loss_reweight', type=int, choices=[0,1], default=1,
                            help='SNR loss weighting; independent of timestep sampling.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        dims = ast.literal_eval(args.dims)
        if not isinstance(dims, list) or not dims or any(type(d) != int or d <= 0 for d in dims):
            raise ValueError('dims must be a nonempty list of positive integers')
        out_dims = dims + [self.item_num-1]
        self.network = DNN(out_dims[::-1], out_dims, args.emb_size)
        self.diffusion = Diffusion(args.steps, args.noise_scale, args.noise_min, args.noise_max,args.mean_type)
        self.sampling_steps = args.sampling_steps
        self.sampling = args.sampling
        self.loss_reweight = bool(args.loss_reweight)
        if not 0 <= self.sampling_steps <= args.steps:
            raise ValueError('Invalid sampling_steps')
        train = corpus.data_df['train']
        self.train_history = sp.csr_matrix((np.ones(len(train), dtype=np.float32),
            (train.user_id.to_numpy(), train.item_id.to_numpy()-1)),
            shape=(self.user_num, self.item_num-1))
        self.train_history.data[:] = 1

    def history_for(self, users):
        rows = users.detach().cpu().numpy()
        return torch.from_numpy(self.train_history[rows].toarray()).to(users.device)

    def forward(self, feed_dict):
        history = self.history_for(feed_dict['user_id'])
        if self.training:
            loss = self.diffusion.training_loss(self.network, history, self.sampling, self.loss_reweight)
            return {'diffusion_loss': loss, 'prediction': history[:, :1]}
        scores = self.diffusion.predict(self.network, history, self.sampling_steps)
        scores = torch.cat([scores.new_full((len(scores), 1), -torch.inf), scores], dim=1)
        return {'prediction': scores.gather(1, feed_dict['item_id'])}

    def loss(self, out_dict):
        return out_dict['diffusion_loss']

    class Dataset(GeneralModel.Dataset):
        def __init__(self, model, corpus, phase):
            super().__init__(model, corpus, phase)
            if phase == 'train':
                self.data = {'user_id': sorted(corpus.data_df['train'].user_id.unique())}

        def _get_feed_dict(self, index):
            if self.phase == 'train':
                return {'user_id': self.data['user_id'][index], 'item_id': np.array([0], dtype=np.int64)}
            return super()._get_feed_dict(index)

        def actions_before_epoch(self):
            pass  # Each training user appears exactly once; no negative sampling.
