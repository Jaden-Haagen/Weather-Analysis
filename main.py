import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

def load_weather_data(file_path):
    """Load weather data from a CSV file."""
    return pd.read_csv(file_path)

def plot_temp_trends(df):
    # Plot temperature trends over time
    df.plot(y='TAVG', title='Average Temperature Over Time')
    plt.xlabel('Date')
    plt.ylabel('Average Temperature (°F)')
    plt.show()

def plot_prec_trends(df):
    #Plot precipitation trends over time
    df.plot(y='PRCP', title='Precipitation Over Time')
    plt.xlabel('Date')
    plt.ylabel('Precipitation (in)')
    plt.show()

def plot_stl_decomposition(data, seasonal, trend):
    #plot the STL decomposition of the data
    stl = STL(data, seasonal=seasonal, trend=trend)
    result = stl.fit()
    result.plot()
    plt.show()
    print(result.trend)

def main():
    # Load weather data
    weather_data = load_weather_data('WeatherAnalyst/20052025WeatherData.csv')
    
    # Display the first few rows of the dataset to make sure it's loaded correctly
    print(weather_data.head())
    
    #Ensure DATE column is in datetime format
    weather_data['DATE'] = pd.to_datetime(weather_data['DATE'])
    #Set index to be date column
    weather_data = weather_data.set_index('DATE')

    #Ensure no missing days in data
    weather_data = weather_data.asfreq('D')
    print("Rows with missing data:", weather_data.isnull().any(axis=1).sum())
    #Fill missing data using forward fill method
    weather_data = weather_data.ffill()
    print(weather_data.head())
    print("Rows with missing data:", weather_data.isnull().any(axis=1).sum())

    #Reduce size of dataframe to improve readability and performance
    TPDF = weather_data[['TMAX','TMIN','PRCP']].copy()
    #Create average temperature column
    TPDF['TAVG'] = (TPDF['TMAX'] + TPDF['TMIN']) / 2
    print(TPDF.head())
    
    #Graph average temperature over time
    #plot_temp_trends(TPDF)

    #Graph precipitation over time
    #plot_prec_trends(TPDF)

    #Break down by months instead of days to make trends easier to read on graphs
    '''monthly_data = TPDF.resample('ME').agg({
    'TMAX': ['mean', 'max'],
    'TMIN': ['mean', 'min'],
    'PRCP': ['sum', 'max']
    })  '''
    #print(monthly_data[monthly_data.index.month == 12])

    #STL Decomposition for temperature
    #plot_stl_decomposition(TPDF['TMAX'], seasonal=365, trend=7001)
    
    #STL Decomposition for precipitation
    #plot_stl_decomposition(TPDF['PRCP'], seasonal=365, trend=7001)
    
    #Aggregate data
    monthly = TPDF.resample('ME').agg({
    'TMAX': 'mean',
    'TMIN': 'mean',
    'PRCP': 'sum'
    })
    #monthly['TAVG'] = (monthly['TMAX'] + monthly['TMIN']) / 2
    #Plot resampled temperature data
    '''monthly.plot(y='TMAX', title='Average Temperature Over Time')
    plt.xlabel('Date')
    plt.ylabel('Average Temperature (°F)')
    plt.show()'''
    #Plot resampled precipitation data
    '''monthly.plot(y='PRCP', title='Precipitation Over Time')
    plt.xlabel('Date')
    plt.ylabel('Precipitation (in)')
    plt.show()'''
    #Plat all temperature and precipitation data together for easy comparison
    plt.figure(figsize=(12,6))
    plt.plot(monthly.index, monthly['TMAX'], color='red', label='Average Max Temperature')
    plt.plot(monthly.index, monthly['TMIN'], color='blue', label='Average Min Temperature')
    plt.fill_between(monthly.index, monthly['TMIN'], monthly['TMAX'], color='lightgray', alpha=0.5)#assist in visualizing temp range
    plt.plot(monthly.index, monthly['PRCP'], color='darkgreen', label='Precipitation')
    plt.yticks(np.arange(0, monthly['TMAX'].max() + 5, 5))
    plt.grid(True, axis='y', alpha=0.3)
    plt.xlabel('Date')
    plt.ylabel('Temperature (°F) / Precipitation (in)')
    plt.legend()
    #plt.show()

    #Predictive models
    #Holt-Winters Forecasting for temperature
    model = ExponentialSmoothing(monthly['TMAX'], seasonal='add', seasonal_periods=12).fit()
    forecast = model.forecast(60) #forecast for next 60 months (5 years)
    plt.figure(figsize=(12,6))
    plt.plot(monthly.index, monthly['TMAX'], label='Historical TMAX')
    plt.plot(forecast.index, forecast, label='Forecasted TMAX')
    plt.axvline(x=monthly.index[-1], color='gray', linestyle='--', label='Forecast Start')
    plt.ylabel('Temperature (°F)')
    plt.xlabel('Date')
    plt.title('Holt-Winters Forecast - 5 Years')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    #plt.show()

    #ARIMA Forecasting for temperature
    model_arima = ARIMA(monthly['TMAX'], order=(5,0,1), seasonal_order=(1,0,1,12)).fit()
    forecast_arima = model_arima.forecast(60) #forecast for next 60 months (5 years)
    plt.figure(figsize=(12,6))
    plt.plot(monthly.index, monthly['TMAX'], label='Historical TMAX')
    plt.plot(forecast_arima.index, forecast_arima, label='ARIMA Forecasted TMAX')
    plt.axvline(x=monthly.index[-1], color='gray', linestyle='--', label='Forecast Start')
    plt.ylabel('Temperature (°F)')
    plt.xlabel('Date')
    plt.title('ARIMA Forecast - 5 Years')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

#run main function
if __name__ == "__main__":
    main()