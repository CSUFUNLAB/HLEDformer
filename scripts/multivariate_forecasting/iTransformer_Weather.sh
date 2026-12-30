export CUDA_VISIBLE_DEVICES=3

seq_len=96
model_name=iTransformer
lradj=type1
#lr=0.0006
#96 192 336 720 --lradj sigmoid 32 0.0005  batch_size 32 lradj type1 learning_rate 0.00045 batch_size 2 lradj type1 learning_rate 0.0001
for pred_len in 96 192 336 720
do

for lr in 0.0006 0.00065 0.0007 0.00075 0.0008
do

nohup python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --use_norm 0 \
  --model_id weather_$seq_len'_'$pred_len'_'$lr'_'$lradj \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --e_layers 4 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --d_model 32 \
  --d_ff 32 \
  --lradj $lradj \
  --batch_size 2 \
  --learning_rate $lr \
  --itr 1 &

echo '====================================================================================================================='
done
done