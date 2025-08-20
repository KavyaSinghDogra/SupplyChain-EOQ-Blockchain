from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from statsmodels.tsa.statespace.sarimax import SARIMAX
import hashlib
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from statsmodels.tsa.stattools import adfuller, acf, pacf
from itertools import product

app = Flask(__name__)

# Stochastic EOQ Calculation with Variability Adaptation
def calculate_stochastic_eoq(demand_mean, demand_std, setup_cost, holding_cost, service_level, lead_time):
    z = -np.log(1 - service_level)
    safety_stock = z * demand_std * np.sqrt(lead_time)
    eoq = np.sqrt((2 * demand_mean * setup_cost) / holding_cost)
    return eoq + safety_stock

class Block:
    def __init__(self, index, previous_hash, timestamp, data, hash, nonce):
        self.index = index
        self.previous_hash = previous_hash
        self.timestamp = timestamp
        self.data = data
        self.hash = hash
        self.nonce = nonce

class Blockchain:
    def __init__(self, difficulty=3):  # Increased difficulty
        self.chain = []
        self.difficulty = difficulty
        self.create_genesis_block()

    def create_genesis_block(self):
        genesis_block = self.mine_block(0, "0", time.time(), "Genesis Block")
        self.chain.append(genesis_block)

    def hash_block(self, index, previous_hash, timestamp, data, nonce):
        value = f"{index}{previous_hash}{timestamp}{data}{nonce}"
        return hashlib.sha256(value.encode('utf-8')).hexdigest()

    def mine_block(self, index, previous_hash, timestamp, data):
        nonce = 0
        while True:
            hash_value = self.hash_block(index, previous_hash, timestamp, data, nonce)
            if hash_value[:self.difficulty] == '0' * self.difficulty:
                return Block(index, previous_hash, timestamp, data, hash_value, nonce)
            nonce += 1

    def add_block(self, data):
        previous_block = self.chain[-1]
        index = len(self.chain)
        timestamp = time.time()
        previous_hash = previous_block.hash
        block = self.mine_block(index, previous_hash, timestamp, data)
        self.chain.append(block)

# Optimized SARIMA Model Selection
def optimize_sarima(data):
    p = d = q = range(0, 3)
    seasonal_p = seasonal_d = seasonal_q = range(0, 2)
    seasonal_period = [12]
    best_aic = float("inf")
    best_order = None
    best_seasonal_order = None
    
    for order in product(p, d, q):
        for seasonal_order in product(seasonal_p, seasonal_d, seasonal_q, seasonal_period):
            try:
                model = SARIMAX(data['Demand'], order=order, seasonal_order=seasonal_order)
                result = model.fit(disp=False)
                if result.aic < best_aic:
                    best_aic = result.aic
                    best_order = order
                    best_seasonal_order = seasonal_order
            except:
                continue
    return best_order, best_seasonal_order

# Train SARIMA Model
def train_sarima_model(data):
    order, seasonal_order = optimize_sarima(data)
    model = SARIMAX(data['Demand'], order=order, seasonal_order=seasonal_order)
    return model.fit(disp=False)

# Forecast Demand
def forecast_demand(model, periods):
    return model.get_forecast(steps=periods).predicted_mean

# Simulate Supply Chain Operations
def simulate_supply_chain(demand_forecast, eoq, setup_cost, holding_cost, lead_time):
    inventory_level = 0
    total_cost = 0
    orders = []
    
    for period, demand in enumerate(demand_forecast):
        if inventory_level < demand:
            order_quantity = max(eoq, demand - inventory_level)
            orders.append((period, order_quantity))
            inventory_level += order_quantity
            total_cost += setup_cost
        inventory_level -= demand
        total_cost += holding_cost * max(0, inventory_level)
    
    return orders, total_cost

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/results', methods=['POST'])
def results():
    annual_demand_mean = float(request.form['annual_demand_mean'])
    demand_std = float(request.form['demand_std'])
    setup_cost = float(request.form['setup_cost'])
    holding_cost = float(request.form['holding_cost'])
    service_level = float(request.form['service_level'])
    lead_time = int(request.form['lead_time'])

    # Enhanced EOQ Calculation
    eoq = calculate_stochastic_eoq(annual_demand_mean, demand_std, setup_cost, holding_cost, service_level, lead_time)
    
    # Secure Blockchain Integration
    blockchain = Blockchain()
    blockchain.add_block({"event": "Order Placed", "quantity": eoq})
    blockchain.add_block({"event": "Order Received", "quantity": eoq})
    blockchain_data = [{"index": block.index, "hash": block.hash, "nonce": block.nonce} for block in blockchain.chain]

    # Advanced Demand Forecasting
    data = pd.DataFrame({'Period': np.arange(1, 61), 'Demand': np.random.poisson(lam=200, size=60)})
    train_data, test_data = train_test_split(data, test_size=0.2, shuffle=False)
    model = train_sarima_model(train_data)
    forecasted_demand = forecast_demand(model, len(test_data))
    
    # Simulated Supply Chain Optimization
    orders, total_cost = simulate_supply_chain(forecasted_demand, eoq, setup_cost, holding_cost, lead_time)

    # Advanced Visualization with Confidence Interval
    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(forecasted_demand)), forecasted_demand, label='Forecasted Demand', linestyle='dashed')
    plt.scatter(*zip(*orders), color='red', label='Orders', zorder=5)
    plt.xlabel('Period')
    plt.ylabel('Units')
    plt.legend()
    plt.title('Forecasted Demand & Optimized Orders')
    
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    
    return render_template('results.html', eoq=eoq, blockchain_data=blockchain_data, total_cost=total_cost, plot_url=plot_url)

if __name__ == '__main__':
    app.run(debug=True)