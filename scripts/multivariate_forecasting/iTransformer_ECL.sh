export CUDA_VISIBLE_DEVICES=1

seq_len=96
model_name=iTransformer
lradj=sigmoid #type1
#learning_rate 0.0005 batch_size 16 --lradj sigmoid --learning_rate 0.0006 --use_norm 1 1.5 2 4 batch_size 16 lradj sigmoid learning_rate 0.0003  2 type1 0.0006 d_model 256
for pred_len in 96 192 336 720
do

for lr in 0.0008
do

nohup python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --use_norm 0 \
  --model_id ECL_$seq_len'_'$pred_len'_'$lr'_'$lradj \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --e_layers 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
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