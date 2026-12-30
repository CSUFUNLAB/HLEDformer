export CUDA_VISIBLE_DEVICES=2

seq_len=96
model_name=iTransformer
lradj=type1
#336 720 --e_layers 2 --d_model 256 --batch_size 32 --lradj type1 --learning_rate 0.00015 batch_size 2 lradj type1 learning_rate 0.0006 d_ff 256
for pred_len in 96 192 336 720
do

for lr in 0.003
do

nohup python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --use_norm 1 \
  --model_id ETTm1_$seq_len'_'$pred_len'_'$lr'_'$lradj \
  --model $model_name \
  --data ETTm1 \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --d_model 8 \
  --d_ff 16 \
  --lradj $lradj \
  --batch_size 2 \
  --learning_rate $lr \
  --itr 1 &

echo '====================================================================================================================='
done
done