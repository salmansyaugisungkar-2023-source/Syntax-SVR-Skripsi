#=================================================
# LIBRARY
#=================================================
library(prettydoc)
library(rmdformats)
library(aTSA)
library(FinTS)
library(lmtest)
library(forecast)
library(TSA)
library(tseries)
library(xts)
library(tidyverse)
library(dygraphs)
library(MLmetrics)
library(e1071)
library(readr)
library(readxl)
library(dplyr)

#=================================================
# IMPORT DATA
#=================================================
data1 <- read_excel("/Users/salmansyaugisungkar/Downloads/Data Inflasi US.xlsx")

# Ambil kolom inflasi (kolom ke-2)
data <- data.frame(
  Data = data1[[2]]
)

View(data)

#=================================================
# UJI NONlINEARITAS
#=================================================
y <- data$Data
x <- 1:length(y)

white.test(y, x)
terasvirta.test(y, x)

#=================================================
# PACF
#=================================================
pacf(y, lag.max = 30)

#=================================================
# MEMBUAT LAG
# (Misal PACF signifikan sampai lag 2)
#=================================================
data$Lag1 <- dplyr::lag(data$Data, 1)
data$Lag2 <- dplyr::lag(data$Data, 2)
data$Lag3 <- dplyr::lag(data$Data, 3)

# Menghapus NA akibat lag
data <- na.omit(data)

View(data)

#=================================================
# TRAINING TESTING
#=================================================
training <- data[1:278, ]
testing  <- data[279:nrow(data), ]

training <- as.data.frame(training)
testing  <- as.data.frame(testing)

#=================================================
# MODEL SVR TRAINING
#=================================================
modelsvrtraining <- svm(
  formula = Data ~ .,
  data = training,
  kernel = "sigmoid",
  scale = TRUE
)

modelsvrtraining

# Prediksi training
prediksisvrtraining <- predict(modelsvrtraining, training)

#=================================================
# PLOT TRAINING
#=================================================
par(mfrow = c(2,1))

ts.plot(training$Data,
        main = "Data Training Aktual")

ts.plot(prediksisvrtraining,
        main = "Prediksi SVR Training")

#=================================================
# PLOT AKTUAL VS PREDIKSI TRAINING
#=================================================
plot(training$Data,
     type = "l",
     col = "black",
     lwd = 2,
     main = "Aktual vs Prediksi Training",
     ylab = "Inflasi")

lines(prediksisvrtraining,
      col = "red",
      lwd = 2)

legend("topleft",
       legend = c("Aktual", "Prediksi"),
       col = c("black", "red"),
       lty = c(1,1),
       lwd = c(2,2))

#=================================================
# EVALUASI TRAINING
#=================================================
rmse_training <- RMSE(prediksisvrtraining, training$Data)

mape_training <- mean(abs((training$Data - prediksisvrtraining)/training$Data)) * 100

# R-SQUARE TRAINING
SSE_train <- sum((training$Data -
                    prediksisvrtraining)^2)

SST_train <- sum((training$Data -
                    mean(training$Data))^2)

R2_train <- 1 - (SSE_train/SST_train)

cat("\nRMSE Training =", rmse_training)
cat("\nMAPE Training =", round(mape_training,2), "%")
cat("\nR-Square Training =", round(R2_train,4))

#=================================================
# TUNING PARAMETER SVR
#=================================================
trainingframe <- data.frame(training)

# Loose Grid
tune_coarse <- tune(
  svm,
  Data ~ .,
  data = trainingframe,
  kernel = "sigmoid",
  tunecontrol = tune.control(cross = 5),
  ranges = list(
    cost = 2^(1:8), 
    coef0   = c(-1, 0, 0.5, 1), 
    gamma = c(0.01, 0.1, 0.5, 1),
    epsilon = c(0, 0.1, 0.5, 1)
  )
)

# Lihat hasil terbaik
best_coarse <- tune_coarse$best.parameters
print(best_coarse)

#Finner 
set.seed(123)
tune_fine <- tune(
  svm,
  Data ~ .,
  data = trainingframe,
  kernel = "sigmoid",
  tunecontrol = tune.control(cross = 10),  # bisa pakai CV lebih besar di sini
  ranges = list(
    cost = 2^(seq(
      log2(best_coarse$cost) - 1,
      log2(best_coarse$cost) + 1,
      by = 0.5)),                # zoom ±1 di sekitar best cost
    gamma = seq(
      max(0.001, best_coarse$gamma - 0.1),
      best_coarse$gamma + 0.1,
      by = 0.02),                  # zoom ±0.1 di sekitar best gamma
    coef0   = seq(
      best_coarse$coef0 - 0.5,
      best_coarse$coef0 + 0.5,      # zoom ±0.5 di sekitar best coef
      by = 0.1),
    epsilon = seq(
      max(0, best_coarse$epsilon - 0.1),
      best_coarse$epsilon + 0.1,
      by = 0.02)                 # zoom ±0.1 di sekitar best epsilon
  )
)

#=================================================
# PARAMETER TERBAIK
#=================================================
summary(tune_fine)
bestparams <- tune_fine$best.parameters  # dataframe nilai parameter terbaik
bestparams

bestmodel <- tune_fine$best.model        # model SVM yang sudah di-fit dengan parameter terbaik

#=================================================
# PREDIKSI TRAINING HASIL TUNING
#=================================================
prediksisvrtrainingtuned <- predict(
  bestmodel,
  training
)

#=================================================
# PLOT TRAINING TUNED
#=================================================
plot(training$Data,
     type = "l",
     col = "black",
     lwd = 2,
     main = "Aktual vs Prediksi Training Tuned",
     ylab = "Inflasi")

lines(prediksisvrtrainingtuned,
      col = "blue",
      lwd = 2)

legend("topleft",
       legend = c("Aktual", "Prediksi Tuned"),
       col = c("black", "blue"),
       lty = c(1,1),
       lwd = c(2,2))

#=================================================
# EVALUASI TRAINING TUNED
#=================================================
rmse_training_tuned <- RMSE(
  prediksisvrtrainingtuned,
  training$Data
)

mape_training_tuned <- mean(
  abs((training$Data -
         prediksisvrtrainingtuned) /
        training$Data)
) * 100

# R2 TRAINING TUNED
SSE_train_tuned <- sum(
  (training$Data -
     prediksisvrtrainingtuned)^2
)

SST_train_tuned <- sum(
  (training$Data -
     mean(training$Data))^2
)

R2_train_tuned <- 1 - (
  SSE_train_tuned/SST_train_tuned
)

cat("\nRMSE Training Tuned =",
    rmse_training_tuned)

cat("\nMAPE Training Tuned =",
    round(mape_training_tuned,2), "%")

cat("\nR-Square Training Tuned =",
    round(R2_train_tuned,4))

#=================================================
# PREDIKSI TESTING
#=================================================
prediksisvrtesting <- predict(
  bestmodel,
  testing
)

#=================================================
# PLOT TESTING
#=================================================
plot(testing$Data,
     type = "l",
     col = "black",
     lwd = 2,
     main = "Aktual vs Prediksi Testing",
     ylab = "Inflasi")

lines(prediksisvrtesting,
      col = "red",
      lwd = 2)

legend("topleft",
       legend = c("Aktual Testing",
                  "Prediksi Testing"),
       col = c("black","red"),
       lty = c(1,1),
       lwd = c(2,2))

#=================================================
# EVALUASI TESTING
#=================================================
rmse_testing <- RMSE(
  prediksisvrtesting,
  testing$Data
)

mape_testing <- mean(
  abs((testing$Data -
         prediksisvrtesting) /
        testing$Data)
) * 100

# R2 TESTING
SSE_test <- sum(
  (testing$Data -
     prediksisvrtesting)^2
)

SST_test <- sum(
  (testing$Data -
     mean(testing$Data))^2
)

R2_test <- 1 - (SSE_test/SST_test)

#=================================================
# HASIL TESTING
#=================================================
hasil <- cbind(
  testing$Data,
  prediksisvrtesting
)

colnames(hasil) <- c(
  "Data Aktual",
  "Data Prediksi"
)

print(hasil)

cat("\nRMSE Testing =",
    rmse_testing)

cat("\nMAPE Testing =",
    round(mape_testing,2), "%")

cat("\nR-Square Testing =",
    round(R2_test,4))


#=================================================
# FEATURE IMPORTANCE (PERMUTATION IMPORTANCE)
#=================================================

# RMSE baseline
baseline_rmse <- RMSE(
  prediksisvrtesting,
  testing$Data
)

# Nama variabel prediktor
fitur <- c("Lag1", "Lag2", "Lag3")

# Menyimpan hasil importance
importance <- data.frame(
  Variabel = fitur,
  RMSE_Baru = NA,
  Kenaikan_RMSE = NA
)

set.seed(123)

for(i in 1:length(fitur)){
  
  # Copy data testing
  testing_perm <- testing
  
  # Acak satu variabel
  testing_perm[[fitur[i]]] <- sample(
    testing_perm[[fitur[i]]]
  )
  
  # Prediksi ulang
  pred_perm <- predict(
    bestmodel,
    testing_perm
  )
  
  # Hitung RMSE baru
  rmse_perm <- RMSE(
    pred_perm,
    testing$Data
  )
  
  importance$RMSE_Baru[i] <- rmse_perm
  
  importance$Kenaikan_RMSE[i] <-
    rmse_perm - baseline_rmse
}

# Urutkan dari yang paling penting
importance <- importance[
  order(-importance$Kenaikan_RMSE),
]

print(importance)

#=================================================
# PLOT FEATURE IMPORTANCE
#=================================================

barplot(
  importance$Kenaikan_RMSE,
  names.arg = importance$Variabel,
  main = "Feature Importance SVR",
  ylab = "Kenaikan RMSE",
  col = "lightblue"
)

# Simpan plot
png(
  filename = "/Users/salmansyaugisungkar/Downloads/feature_importance_sigmoid.png",
  width = 3000,
  height = 1800,
  res = 300
)

barplot(
  importance$Kenaikan_RMSE,
  names.arg = importance$Variabel,
  main = "",
  ylab = "Kenaikan RMSE",
  col = "lightblue"
)

dev.off()
