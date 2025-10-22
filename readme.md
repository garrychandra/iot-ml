run:
docker exec -it weather-spark-master python3 /project/train_lstm.py

predict: 
docker exec -it weather-spark-master python3 /project/predict_today.py