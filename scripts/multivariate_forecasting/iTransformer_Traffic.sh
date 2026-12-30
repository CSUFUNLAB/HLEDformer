export CUDA_VISIBLE_DEVICES=1

seq_len=96
model_name=iTransformer
#96 192 336 720 e_layers 4 --learning_rate 0.0005 use_norm 0 tau=4 batch_size 16 sigmoid 0.0006 batch_size 8 lradj sigmoid learning_rate 0.0004
for pred_len in 96 192 336 720
do

for lr in 0.00045
do

nohup python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --use_norm 0 \
  --model_id traffic_$seq_len'_'$pred_len'_'$lr \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --e_layers 4 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --lradj sigmoid \
  --batch_size 8 \
  --learning_rate $lr \
  --itr 1 &
  
echo '====================================================================================================================='
done
done