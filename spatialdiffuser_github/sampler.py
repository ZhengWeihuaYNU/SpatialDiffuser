import torch
from tqdm import tqdm
import numpy as np

def model_sample_cdiff1(model, device, dataloader, total_sample, time, n_T):
    noise = []
    i = 0
    for _, x_cond in dataloader: 
        x_cond = x_cond.float().to(device) 
        t = torch.from_numpy(np.repeat(time, x_cond.shape[0])).long().to(device) #一个批次中所有的数据时间步都是t
        # celltype = celltype.to(device)
#        if not is_condi:
#            n = model(total_sample[i:i+len(x_cond)], t, None) #生成预测结果
#            n = model(total_sample[i:i+len(x_cond)], t, None, 0) #生成预测结果

#        else:
#        mask= torch.zeros(x_cond.shape[0]).to(device)
#        mask= 0
        n = model(total_sample[i:i+len(x_cond)], t, x_cond) 
        noise.append(n)
        i = i+len(x_cond)
    noise = torch.cat(noise, dim=0)
    return noise

def sample_cdiff1(model,
                dataloader,
                noise_scheduler,
                gt = None,
                num_step=1000,
                device=torch.device('cuda:1'),
                sample_shape=(7060, 2000),
                sample_intermediate=200,
                model_pred_type: str = 'noise',
                is_classifier_guidance=False,
                omega=0.1):
    """_summary_

    Args:
        model (_type_): denoising model
        dataloader (_type_): _description_
        noise_scheduler (_type_): _description_
        mask (_type_, optional): _mask_. Defaults to None.
        gt (_type_, optional): _used to get the part of the data that is not missing_. Defaults to None.
        device (_type_, optional): _device_. Defaults to torch.device('cuda:1').
        num_step (int, optional): _timestep_. Defaults to 1000.
        sample_shape (tuple, optional): _sample shape_. Defaults to (7060, 2000).
        is_condi (bool, optional): _whether to use condition_. Defaults to False.
        sample_intermediate (int, optional): _early termination_. Defaults to 200.
        model_pred_type (str, optional): _preditc noise or x0_. Defaults to 'noise'.
        is_classifier_guidance (bool, optional): whether to use cfg. Defaults to False.
        omega (float, optional): classifier guidance hyperparameter. Defaults to 0.1.

    Returns:
        _type_: recon_x
    """
    model.eval()
    x_t = torch.randn(sample_shape[0], sample_shape[1]).to(device) #随机噪声x_t
    timesteps = list(range(num_step))[::-1]  #一个倒序时间步列表
#    mask = torch.tensor(mask).to(device) #列表，条件部分为1非条件为0
    gt = torch.tensor(gt).to(device) #条件
    n_T= num_step
#    x_t =  x_t * (1 - mask) + gt * mask #即，包含了条件部分与非条件部分，其中非条件部分为随机噪声

    
    if sample_intermediate:
        timesteps = timesteps[:sample_intermediate]

    ts = tqdm(timesteps)
    for t_idx, time in enumerate(ts): #注意这个不是批次是时间步
        ts.set_description_str(desc=f'time: {time}')
        with torch.no_grad():
            
            model_output = model_sample_cdiff1(model,
                                        device=device,
                                        dataloader=dataloader,
                                        total_sample=x_t,  # x_t
                                        time=time,
                                        n_T= n_T)
            if is_classifier_guidance:
                model_output_uncondi = model_sample_cdiff1(model,
                                                    device=device,
                                                    dataloader=dataloader,
                                                    total_sample=sample,
                                                    time=time,
                                                    n_T= n_T)
                model_output = (1 + omega) * model_output - omega * model_output_uncondi

        # x_{t-1}
        #迭代，每个时间步都生成前一个时间步的结果，直至x_0
        x_t, _ = noise_scheduler.step(model_output,  # noise
                                         torch.from_numpy(np.array(time)).long().to(device),
                                         x_t,
                                         model_pred_type=model_pred_type)

#        if mask is not None:
#            x_t = x_t * (1. - mask) + mask * gt  

        if time == 0 and model_pred_type == 'x_start':
            sample = model_output

    recon_x = x_t.detach().cpu().numpy()
    return recon_x