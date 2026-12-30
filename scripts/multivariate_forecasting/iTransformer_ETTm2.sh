export CUDA_VISIBLE_DEVICES=1

seq_len=96
model_name=iTransformer
lradj=type1
#336 720 type1 16 0.0005 --use_norm 1 batch_size 8 lradj sigmoid learning_rate 0.0001 batch_size 16 lradj type1 learning_rate 0.00045 ETTm2 0.2687 0.3156 best batch_size 2 lradj type1 learning_rate 0.00015
for pred_len in 96 192 336 720
do

#for lr in 0.00065 0.0007 0.00075 0.0008 0.00085 0.0009
for lr in 0.00025
do

nohup python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --use_norm 1 \
  --model_id ETTm2_$seq_len'_'$pred_len'_'$lradj'_'$lr \
  --model $model_name \
  --data ETTm2 \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --d_model 256 \
  --d_ff 256 \
  --lradj $lradj \
  --batch_size 2 \
  --learning_rate $lr \
  --itr 1 &

echo '====================================================================================================================='
done
done