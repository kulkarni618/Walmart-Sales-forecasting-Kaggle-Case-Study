# Walmart-Sales-forecasting-Kaggle-Case-Study

![Image](https://github.com/user-attachments/assets/b123ce55-418e-4fea-9152-fd58324b8e8f)

Introduction:
Welcome to this Kaggle case study on sales forecasting for retail stores. In today's highly competitive retail landscape, accurate sales forecasting is crucial for businesses to optimize their operations, plan inventory, and make informed decisions. This case study explores the task of predicting future sales for each store and department based on historical sales data and other relevant factors.

Objective:
The primary objective of this case study is to develop a robust sales forecasting model that can provide accurate predictions for retail sales. By leveraging advanced data analysis and modeling techniques, we aim to uncover key factors influencing sales, identify seasonal patterns, and ultimately improve the accuracy of our forecasts.

Dataset Overview:
The dataset provided for this case study consists of three main files: "stores.csv," "train.csv," and "features.csv." The "stores.csv" file contains information about the retail stores, including their types and sizes. The "train.csv" file contains historical sales data, along with various features such as temperature, fuel price, and markdowns. The "features.csv" file provides additional features like CPI (Consumer Price Index) and unemployment rate.

# Exploration
import numpy as np 
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.io as pio
import plotly.express as px

# Model Implemenation 
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
/kaggle/input/walmart-recruiting-store-sales-forecasting/train.csv.zip
/kaggle/input/walmart-recruiting-store-sales-forecasting/sampleSubmission.csv.zip
/kaggle/input/walmart-recruiting-store-sales-forecasting/stores.csv
/kaggle/input/walmart-recruiting-store-sales-forecasting/features.csv.zip
/kaggle/input/walmart-recruiting-store-sales-forecasting/test.csv.zip
Methodology:
Data Exploration and Preprocessing: We start by exploring the provided dataset, gaining a deep understanding of the available features, their relationships, and potential challenges. Through careful preprocessing, we handle missing values, encode categorical variables, and prepare the data for further analysis.

Exploratory Data Analysis (EDA): Armed with a rich dataset, we embark on an exploratory journey to uncover hidden patterns, trends, and correlations. Engaging visualizations and statistical techniques help us understand the key factors influencing sales, detect seasonal variations, and identify any intriguing trends that may influence business decisions.

Time Series Analysis: Equipped with a solid foundation from EDA, we employ time series analysis techniques to capture the temporal patterns within the sales data. Leveraging the power of models like ARIMA (Autoregressive Integrated Moving Average), we aim to build a forecasting model that can capture the complex dynamics of retail sales.

train = pd.read_csv('../input/walmart-recruiting-store-sales-forecasting/train.csv.zip')
test = pd.read_csv('../input/walmart-recruiting-store-sales-forecasting/test.csv.zip')
stores = pd.read_csv('../input/walmart-recruiting-store-sales-forecasting/stores.csv')
features = pd.read_csv('../input/walmart-recruiting-store-sales-forecasting/features.csv.zip')
sample_submission = pd.read_csv('../input/walmart-recruiting-store-sales-forecasting/sampleSubmission.csv.zip')
1. Data Exploration
train.head()
Store	Dept	Date	Weekly_Sales	IsHoliday
0	1	1	2010-02-05	24924.50	False
1	1	1	2010-02-12	46039.49	True
2	1	1	2010-02-19	41595.55	False
3	1	1	2010-02-26	19403.54	False
4	1	1	2010-03-05	21827.90	False
train.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 421570 entries, 0 to 421569
Data columns (total 5 columns):
 #   Column        Non-Null Count   Dtype  
---  ------        --------------   -----  
 0   Store         421570 non-null  int64  
 1   Dept          421570 non-null  int64  
 2   Date          421570 non-null  object 
 3   Weekly_Sales  421570 non-null  float64
 4   IsHoliday     421570 non-null  bool   
dtypes: bool(1), float64(1), int64(2), object(1)
memory usage: 13.3+ MB
train.describe()
Store	Dept	Weekly_Sales
count	421570.000000	421570.000000	421570.000000
mean	22.200546	44.260317	15981.258123
std	12.785297	30.492054	22711.183519
min	1.000000	1.000000	-4988.940000
25%	11.000000	18.000000	2079.650000
50%	22.000000	37.000000	7612.030000
75%	33.000000	74.000000	20205.852500
max	45.000000	99.000000	693099.360000
stores.head()
Store	Type	Size
0	1	A	151315
1	2	A	202307
2	3	B	37392
3	4	A	205863
4	5	B	34875
# Check for missing values
print("\nMissing Values:")
print(train.isnull().sum())
Missing Values:
Store           0
Dept            0
Date            0
Weekly_Sales    0
IsHoliday       0
dtype: int64
stores.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 45 entries, 0 to 44
Data columns (total 3 columns):
 #   Column  Non-Null Count  Dtype 
---  ------  --------------  ----- 
 0   Store   45 non-null     int64 
 1   Type    45 non-null     object
 2   Size    45 non-null     int64 
dtypes: int64(2), object(1)
memory usage: 1.2+ KB
features.head()
Store	Date	Temperature	Fuel_Price	MarkDown1	MarkDown2	MarkDown3	MarkDown4	MarkDown5	CPI	Unemployment	IsHoliday
0	1	2010-02-05	42.31	2.572	NaN	NaN	NaN	NaN	NaN	211.096358	8.106	False
1	1	2010-02-12	38.51	2.548	NaN	NaN	NaN	NaN	NaN	211.242170	8.106	True
2	1	2010-02-19	39.93	2.514	NaN	NaN	NaN	NaN	NaN	211.289143	8.106	False
3	1	2010-02-26	46.63	2.561	NaN	NaN	NaN	NaN	NaN	211.319643	8.106	False
4	1	2010-03-05	46.50	2.625	NaN	NaN	NaN	NaN	NaN	211.350143	8.106	False
features.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 8190 entries, 0 to 8189
Data columns (total 12 columns):
 #   Column        Non-Null Count  Dtype  
---  ------        --------------  -----  
 0   Store         8190 non-null   int64  
 1   Date          8190 non-null   object 
 2   Temperature   8190 non-null   float64
 3   Fuel_Price    8190 non-null   float64
 4   MarkDown1     4032 non-null   float64
 5   MarkDown2     2921 non-null   float64
 6   MarkDown3     3613 non-null   float64
 7   MarkDown4     3464 non-null   float64
 8   MarkDown5     4050 non-null   float64
 9   CPI           7605 non-null   float64
 10  Unemployment  7605 non-null   float64
 11  IsHoliday     8190 non-null   bool   
dtypes: bool(1), float64(9), int64(1), object(1)
memory usage: 712.0+ KB
Explore Unique values
# Explore unique values in categorical variables
print("\nUnique Store Types:")
print(stores['Type'].unique())
Unique Store Types:
['A' 'B' 'C']
print("\nUnique Departments:")
print(train['Dept'].unique())
Unique Departments:
[ 1  2  3  4  5  6  7  8  9 10 11 12 13 14 16 17 18 19 20 21 22 23 24 25
 26 27 28 29 30 31 32 33 34 35 36 37 38 40 41 42 44 45 46 47 48 49 51 52
 54 55 56 58 59 60 67 71 72 74 77 78 79 80 81 82 83 85 87 90 91 92 93 94
 95 96 97 98 99 39 50 43 65]
print("\nUnique Holidays:")
print(train['IsHoliday'].unique())
Unique Holidays:
[False  True]
2. Feature Engineering
Combining store and department information: The 'Store' and 'Dept' columns are combined into a new column called 'Store_Dept' by concatenating their values as strings. This allows for better representation of the relationship between store and department in the dataset.

Extracting month and year from the Date column: The 'Date' column is parsed into separate columns for month and year. This allows for easier analysis and grouping of data based on these time components.

Calculating the total markdown amount: The individual 'MarkDown' columns are used to calculate the total markdown amount for each record. This aggregation provides a consolidated view of the promotional markdowns for a specific store and department.

Encoding categorical variables: Categorical variables, such as the 'IsHoliday' column, are encoded to numerical format. In the example provided, the 'IsHoliday' column is converted to integer values (0 for False and 1 for True). This enables the use of these variables in machine learning algorithms that require numeric input.

Merging additional features to the train and test datasets: The 'stores' and 'features' datasets are merged with the train and test datasets based on the common columns 'Store' and 'Date'. This combines the relevant additional information (such as store type, size, temperature, fuel price, etc.) with the corresponding records in the train and test datasets.

# Combine store and department information
train['Store_Dept'] = train['Store'].astype(str) + '_' + train['Dept'].astype(str)
test['Store_Dept'] = test['Store'].astype(str) + '_' + test['Dept'].astype(str)
# Extract month and year from the Date column
train['Month'] = pd.to_datetime(train['Date']).dt.month
train['Year'] = pd.to_datetime(train['Date']).dt.year

test['Month'] = pd.to_datetime(test['Date']).dt.month
test['Year'] = pd.to_datetime(test['Date']).dt.year

features['Month'] = pd.to_datetime(features['Date']).dt.month
features['Year'] = pd.to_datetime(features['Date']).dt.year
# Calculate the total markdown amount
features['Total_MarkDown'] = features['MarkDown1'] + features['MarkDown2'] + features['MarkDown3'] + features['MarkDown4'] + features['MarkDown5']
# Encode categorical variables
# Example: One-hot encoding for store types
store_type_dummies = pd.get_dummies(stores['Type'], prefix='Store_Type', drop_first=True)
stores = pd.concat([stores, store_type_dummies], axis=1)
# Merge additional features to the train and test datasets
train = train.merge(stores, on='Store', how='left')
train = train.merge(features, on=['Store', 'Date'], how='left')

test = test.merge(stores, on='Store', how='left')
test = test.merge(features, on=['Store', 'Date'], how='left')
# Print the updated datasets
train.head()
Store	Dept	Date	Weekly_Sales	IsHoliday_x	Store_Dept	Month_x	Year_x	Type	Size	...	MarkDown2	MarkDown3	MarkDown4	MarkDown5	CPI	Unemployment	IsHoliday_y	Month_y	Year_y	Total_MarkDown
0	1	1	2010-02-05	24924.50	False	1_1	2	2010	A	151315	...	NaN	NaN	NaN	NaN	211.096358	8.106	False	2	2010	NaN
1	1	1	2010-02-12	46039.49	True	1_1	2	2010	A	151315	...	NaN	NaN	NaN	NaN	211.242170	8.106	True	2	2010	NaN
2	1	1	2010-02-19	41595.55	False	1_1	2	2010	A	151315	...	NaN	NaN	NaN	NaN	211.289143	8.106	False	2	2010	NaN
3	1	1	2010-02-26	19403.54	False	1_1	2	2010	A	151315	...	NaN	NaN	NaN	NaN	211.319643	8.106	False	2	2010	NaN
4	1	1	2010-03-05	21827.90	False	1_1	3	2010	A	151315	...	NaN	NaN	NaN	NaN	211.350143	8.106	False	3	2010	NaN
5 rows × 25 columns

test.head()
Store	Dept	Date	IsHoliday_x	Store_Dept	Month_x	Year_x	Type	Size	Store_Type_B	...	MarkDown2	MarkDown3	MarkDown4	MarkDown5	CPI	Unemployment	IsHoliday_y	Month_y	Year_y	Total_MarkDown
0	1	1	2012-11-02	False	1_1	11	2012	A	151315	0	...	5147.70	50.82	3639.90	2737.42	223.462779	6.573	False	11	2012	18342.28
1	1	1	2012-11-09	False	1_1	11	2012	A	151315	0	...	3370.89	40.28	4646.79	6154.16	223.481307	6.573	False	11	2012	25633.44
2	1	1	2012-11-16	False	1_1	11	2012	A	151315	0	...	292.10	103.78	1133.15	6612.69	223.512911	6.573	False	11	2012	17838.00
3	1	1	2012-11-23	True	1_1	11	2012	A	151315	0	...	4.17	74910.32	209.91	303.32	223.561947	6.573	True	11	2012	76311.31
4	1	1	2012-11-30	False	1_1	11	2012	A	151315	0	...	NaN	3838.35	150.57	6966.34	223.610984	6.573	False	11	2012	NaN
5 rows × 24 columns

Some Additional Features
Lag Features: Create lag features by shifting the target variable (Weekly_Sales) for a specific time period. This can capture the trend and seasonality in the data.

Rolling Statistics: Calculate rolling statistics such as rolling mean, rolling standard deviation, or rolling sum for the target variable and other relevant features. This can capture the moving average or moving sum over a specific window size.

Holiday Features: Create binary indicators for specific holidays, indicating whether a given week falls within a holiday period or not.

Seasonal Features: Extract seasonal information such as month, quarter, or week of the year, which can help capture recurring patterns.

# Create lag features
train['Weekly_Sales_Lag1'] = train['Weekly_Sales'].shift(1)
train['Weekly_Sales_Lag2'] = train['Weekly_Sales'].shift(2)
# Create rolling statistics
train['Rolling_Mean'] = train['Weekly_Sales'].rolling(window=4).mean()
train['Rolling_Std'] = train['Weekly_Sales'].rolling(window=4).std()
# Convert 'Date' column to datetime type
train['Date'] = pd.to_datetime(train['Date'])

# Create seasonal features
train['Month'] = train['Date'].dt.month
train['Quarter'] = train['Date'].dt.quarter
train['WeekOfYear'] = train['Date'].dt.isocalendar().week
print(train.head())
   Store  Dept       Date  Weekly_Sales  IsHoliday_x Store_Dept  Month_x  \
0      1     1 2010-02-05      24924.50        False        1_1        2   
1      1     1 2010-02-12      46039.49         True        1_1        2   
2      1     1 2010-02-19      41595.55        False        1_1        2   
3      1     1 2010-02-26      19403.54        False        1_1        2   
4      1     1 2010-03-05      21827.90        False        1_1        3   

   Year_x Type    Size  ...  Month_y  Year_y  Total_MarkDown  \
0    2010    A  151315  ...        2    2010             NaN   
1    2010    A  151315  ...        2    2010             NaN   
2    2010    A  151315  ...        2    2010             NaN   
3    2010    A  151315  ...        2    2010             NaN   
4    2010    A  151315  ...        3    2010             NaN   

   Weekly_Sales_Lag1  Weekly_Sales_Lag2  Rolling_Mean   Rolling_Std  Month  \
0                NaN                NaN           NaN           NaN      2   
1           24924.50                NaN           NaN           NaN      2   
2           46039.49           24924.50           NaN           NaN      2   
3           41595.55           46039.49      32990.77  12832.106391      2   
4           19403.54           41595.55      32216.62  13554.047185      3   

   Quarter  WeekOfYear  
0        1           5  
1        1           6  
2        1           7  
3        1           8  
4        1           9  

[5 rows x 32 columns]
3. Data Transformation
Conversion of 'Date' column: The 'Date' column in the train, test, and features datasets is converted from a string format to a datetime format using the pd.to_datetime() function.

Sorting by 'Date': The datasets are sorted in ascending order based on the 'Date' column to ensure that the data is arranged chronologically.

Setting 'Date' as the index: The 'Date' column is set as the index of the train, test, and features datasets using the set_index() method. This allows for easy indexing and time-based operations.

Handling missing values: Any missing values in the datasets are filled with 0 using the fillna() method. This ensures that all cells have a valid value and prevents issues during analysis.

Resetting the index: The index of the train, test, and features datasets is reset using the reset_index() method. This restores the 'Date' column as a regular column and provides a sequential index for the data.

# Convert the 'Date' column to datetime format
train['Date'] = pd.to_datetime(train['Date'])
test['Date'] = pd.to_datetime(test['Date'])
features['Date'] = pd.to_datetime(features['Date'])
# Sort the datasets by 'Date'
train = train.sort_values('Date')
test = test.sort_values('Date')
features = features.sort_values('Date')
# Set 'Date' as the index
train.set_index('Date', inplace=True)
test.set_index('Date', inplace=True)
features.set_index('Date', inplace=True)

# Fill missing values
train.fillna(0, inplace=True)
test.fillna(0, inplace=True)
features.fillna(0, inplace=True)

# Reset index
train.reset_index(inplace=True)
test.reset_index(inplace=True)
features.reset_index(inplace=True)
features.head()
Date	Store	Temperature	Fuel_Price	MarkDown1	MarkDown2	MarkDown3	MarkDown4	MarkDown5	CPI	Unemployment	IsHoliday	Month	Year	Total_MarkDown
0	2010-02-05	1	42.31	2.572	0.0	0.0	0.0	0.0	0.0	211.096358	8.106	False	2	2010	0.0
1	2010-02-05	16	19.79	2.580	0.0	0.0	0.0	0.0	0.0	189.381697	7.039	False	2	2010	0.0
2	2010-02-05	31	39.05	2.572	0.0	0.0	0.0	0.0	0.0	210.752605	8.324	False	2	2010	0.0
3	2010-02-05	21	39.05	2.572	0.0	0.0	0.0	0.0	0.0	210.752605	8.324	False	2	2010	0.0
4	2010-02-05	26	9.55	2.788	0.0	0.0	0.0	0.0	0.0	131.527903	8.488	False	2	2010	0.0
4. EDA (Exploratory Data Analysis)
print("stores.csv columns:")
print(stores.columns)

print("\ntrain.csv columns:")
print(train.columns)

print("\nfeatures.csv columns:")
print(features.columns)
stores.csv columns:
Index(['Store', 'Type', 'Size', 'Store_Type_B', 'Store_Type_C'], dtype='object')

train.csv columns:
Index(['Date', 'Store', 'Dept', 'Weekly_Sales', 'IsHoliday_x', 'Store_Dept',
       'Month_x', 'Year_x', 'Type', 'Size', 'Store_Type_B', 'Store_Type_C',
       'Temperature', 'Fuel_Price', 'MarkDown1', 'MarkDown2', 'MarkDown3',
       'MarkDown4', 'MarkDown5', 'CPI', 'Unemployment', 'IsHoliday_y',
       'Month_y', 'Year_y', 'Total_MarkDown', 'Weekly_Sales_Lag1',
       'Weekly_Sales_Lag2', 'Rolling_Mean', 'Rolling_Std', 'Month', 'Quarter',
       'WeekOfYear'],
      dtype='object')

features.csv columns:
Index(['Date', 'Store', 'Temperature', 'Fuel_Price', 'MarkDown1', 'MarkDown2',
       'MarkDown3', 'MarkDown4', 'MarkDown5', 'CPI', 'Unemployment',
       'IsHoliday', 'Month', 'Year', 'Total_MarkDown'],
      dtype='object')
EDA Stores
# Countplot of store types
plt.figure(figsize=(8, 6))
sns.countplot(data=stores, x='Type')
plt.title('Count of Store Types')
plt.xlabel('Store Type')
plt.ylabel('Count')
plt.show()

# Distribution of store sizes
plt.figure(figsize=(8, 6))
sns.histplot(data=stores, x='Size', kde=True)
plt.title('Distribution of Store Sizes')
plt.xlabel('Store Size')
plt.ylabel('Count')
plt.show()

# Boxplot of store sizes by store type
plt.figure(figsize=(8, 6))
sns.boxplot(data=stores, x='Type', y='Size')
plt.title('Store Sizes by Store Type')
plt.xlabel('Store Type')
plt.ylabel('Store Size')
plt.show()

# Correlation matrix
correlation_matrix = stores.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix - Stores Dataset')
plt.show()
/tmp/ipykernel_20/2358444856.py:2: FutureWarning: The default value of numeric_only in DataFrame.corr is deprecated. In a future version, it will default to False. Select only valid columns or specify the value of numeric_only to silence this warning.
  correlation_matrix = stores.corr()

# Distribution of weekly sales
plt.figure(figsize=(8, 6))
sns.histplot(data=train, x='Weekly_Sales', kde=True)
plt.title('Distribution of Weekly Sales')
plt.xlabel('Weekly Sales')
plt.ylabel('Count')
plt.show()

# Boxplot of weekly sales by store
plt.figure(figsize=(12, 6))
sns.boxplot(data=train, x='Store', y='Weekly_Sales')
plt.title('Weekly Sales by Store')
plt.xlabel('Store')
plt.ylabel('Weekly Sales')
plt.show()

# Boxplot of weekly sales by department
plt.figure(figsize=(16, 6))
sns.boxplot(data=train, x='Dept', y='Weekly_Sales')
plt.title('Weekly Sales by Department')
plt.xlabel('Department')
plt.ylabel('Weekly Sales')
plt.show()

# Line plot of weekly sales over time
plt.figure(figsize=(12, 6))
sns.lineplot(data=train, x='Date', y='Weekly_Sales')
plt.title('Weekly Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Weekly Sales')
plt.xticks(rotation=45)
plt.show()

# Scatter plot of weekly sales vs. temperature
plt.figure(figsize=(8, 6))
sns.scatterplot(data=train, x='Temperature', y='Weekly_Sales')
plt.title('Weekly Sales vs. Temperature')
plt.xlabel('Temperature')
plt.ylabel('Weekly Sales')
plt.show()

# Correlation matrix
correlation_matrix = train.corr()

fig = go.Figure(data=go.Heatmap(
        z=correlation_matrix.values,
        x=correlation_matrix.columns,
        y=correlation_matrix.columns,
        colorscale='Viridis'))

fig.update_layout(
    title='Correlation Matrix - Train Dataset',
    xaxis_title='Features',
    yaxis_title='Features')

# Increase the figure size
fig.update_layout(height=800, width=800)

# Display the interactive plot
pio.show(fig)
/tmp/ipykernel_20/3074106502.py:2: FutureWarning: The default value of numeric_only in DataFrame.corr is deprecated. In a future version, it will default to False. Select only valid columns or specify the value of numeric_only to silence this warning.
  correlation_matrix = train.corr()
Features
# Plotting the distribution of numerical features
numerical_cols = ['Temperature', 'Fuel_Price', 'MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5', 'CPI', 'Unemployment']
fig, ax = plt.subplots(figsize=(15, 10))

for col in numerical_cols:
    sns.histplot(data=features, x=col, kde=True, ax=ax)
    ax.set_title("Distribution of Numerical Features")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Count")

# Plotting the distribution of numerical features using Plotly
fig = px.histogram(features, x=numerical_cols, marginal="rug", nbins=30)
fig.update_layout(height=600, width=900, title="Distribution of Numerical Features")
fig.show()

# Plotting the relationship between features
sns.pairplot(features[numerical_cols])
plt.show()

5. Sales Forecasting
Time Series Analysis: Time series analysis techniques, such as ARIMA (Autoregressive Integrated Moving Average), are applied to model the temporal patterns in sales data. The ARIMA model is fitted to historical sales data and used to forecast future sales.

# Specify the store and department for forecasting
store = 1
department = 1

# Filter the sales data for the specified store and department
sales_data = train[(train['Store'] == store) & (train['Dept'] == department)]['Weekly_Sales']

# Fit ARIMA model to the sales data
model = ARIMA(sales_data, order=(1, 1, 1))  # Example order (p, d, q)
model_fit = model.fit()

# Forecast future sales
forecast_steps = 12  # Specify the number of steps to forecast
forecast = model_fit.forecast(steps=forecast_steps)

# Print the forecasted sales
print(f"Forecasted sales for Store {store} and Department {department}:")
print(forecast)
Forecasted sales for Store 1 and Department 1:
143    25185.325151
144    23917.437422
145    23188.554930
146    22769.535427
147    22528.649761
148    22390.169562
149    22310.560154
150    22264.794348
151    22238.484530
152    22223.359559
153    22214.664525
154    22209.665930
Name: predicted_mean, dtype: float64
/opt/conda/lib/python3.10/site-packages/statsmodels/tsa/base/tsa_model.py:471: ValueWarning:

An unsupported index was provided and will be ignored when e.g. forecasting.

/opt/conda/lib/python3.10/site-packages/statsmodels/tsa/base/tsa_model.py:471: ValueWarning:

An unsupported index was provided and will be ignored when e.g. forecasting.

/opt/conda/lib/python3.10/site-packages/statsmodels/tsa/base/tsa_model.py:471: ValueWarning:

An unsupported index was provided and will be ignored when e.g. forecasting.

/opt/conda/lib/python3.10/site-packages/statsmodels/tsa/base/tsa_model.py:834: ValueWarning:

No supported index is available. Prediction results will be given with an integer index beginning at `start`.

# Plot the forecasted sales
plt.figure(figsize=(10, 6))
plt.plot(sales_data.index, sales_data.values, label='Historical Sales')
plt.plot(forecast.index, forecast, label='Forecasted Sales')
plt.title(f"Sales Forecast for Store {store} and Department {department}")
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.grid(True)
plt.show()

key factors influencing sales
# Specify the store and department for analysis
store = 1
department = 1

# Filter the sales data for the specified store and department
sales_data = train[(train['Store'] == store) & (train['Dept'] == department)][['Date', 'Weekly_Sales']]

# Set the Date column as the index
sales_data.set_index('Date', inplace=True)

# Perform time series decomposition
result = seasonal_decompose(sales_data['Weekly_Sales'], model='additive')
# Plot the decomposition components
plt.figure(figsize=(10, 8))
plt.subplot(4, 1, 1)
plt.plot(result.observed)
plt.title('Observed Sales')
plt.subplot(4, 1, 2)
plt.plot(result.trend)
plt.title('Trend')
plt.subplot(4, 1, 3)
plt.plot(result.seasonal)
plt.title('Seasonal')
plt.subplot(4, 1, 4)
plt.plot(result.resid)
plt.title('Residuals')
plt.tight_layout()
plt.show()

Conclusion:
Sales forecasting stands as a pivotal pillar in the realm of retail analytics, and with the advent of advanced machine learning techniques, its potential has reached new heights. Through this engaging case study, we embark on an exhilarating journey to unlock the secrets of retail sales, extract meaningful insights, and empower our retail partner with an accurate sales forecasting model.

Let's delve into the data, uncover hidden patterns, and pave the way for a future where retail businesses can forecast sales with unparalleled precision and drive their success through data-driven decision-making. Welcome to the fascinating world of sales forecasting!
