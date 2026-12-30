export CUDA_VISIBLE_DEVICES=3

seq_len=96
model_name=iTransformer
seed=2020
#96 192 336 720 --e_layers 2 --d_model 256 --lradj sigmoid --batch_size 16 --learning_rate 0.0005 --use_norm 1 lradj type1  batch_size 32 learning_rate 0.00025 lradj type1 batch_size 8 learning_rate 0.0002
for pred_len in 96 192 336 720
do

for lr in 0.00025
do

nohup python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --use_norm 1 \
  --model_id ETTh1_$seed'_'$seq_len'_'$pred_len'_'$lr \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --d_model 8 \
  --d_ff 4 \
  --lradj type1 \
  --batch_size 2 \
  --learning_rate $lr \
  --itr 1 &
  
echo '====================================================================================================================='
done
done