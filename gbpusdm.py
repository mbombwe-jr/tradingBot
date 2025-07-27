import MetaTrader5 as mt5
import time
import os
import requests
import pandas as pd
import numpy as np
from dotenv import load_dotenv
import warnings
from datetime import datetime, timedelta

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")
load_dotenv()

# Trading Configuration
SYMBOL = "GBPUSDm"           # Trading pair
TIMEFRAME = mt5.TIMEFRAME_M15  # 15-minute timeframe
TRADE_INTERVAL = 30          # 30 seconds between checks
MIN_ACCOUNT_BALANCE = 20.0   # Minimum balance to trade
BASE_LOT_SIZE = 0.02         # Base lot size
CONFIDENCE_THRESHOLD = 0.6   # Minimum confidence
MAX_OPEN_TRADES = 10         # Max open trades
MAX_TRADES_PER_DAY = 50      # Max trades per day
MAX_RISK_PER_TRADE = 0.02    # 2% risk per trade

# News API Configuration
NEWS_API_KEY = os.getenv('NEWS_API_KEY')
NEWS_ENDPOINT = "https://newsapi.org/v2/everything"

class EnhancedTradingBot:
    def __init__(self):
        self.account = None
        self.last_signal_time = None
        self.open_positions = []
        self.trades_today = 0
        self.current_day = datetime.now().day
        self.initialize_mt5()

    def initialize_mt5(self):
        """Initialize MT5 connection."""
        try:
            login = int(os.getenv('EXNESS_LOGIN'))
            password = os.getenv('EXNESS_PASSWORD')
            server = os.getenv('EXNESS_SERVER')

            if not mt5.initialize():
                raise ConnectionError("MT5 initialization failed")

            if not mt5.login(login, password, server):
                raise ConnectionError(f"Login failed: {mt5.last_error()}")

            if not mt5.symbol_select(SYMBOL, True):
                raise ValueError(f"Failed to add {SYMBOL}")

            self.account = self.get_account_status()
            print("MT5 Connection Established")

        except Exception as e:
            print(f"Initialization error: {str(e)}")
            raise

    def get_account_status(self):
        """Retrieve account metrics."""
        account = mt5.account_info()
        if account:
            margin_level = (account.equity / account.margin * 100) if account.margin > 0 else 100.0
            return {
                'balance': account.balance,
                'equity': account.equity,
                'free_margin': account.margin_free,
                'margin': account.margin,
                'margin_level': margin_level
            }
        return None

    def display_account_info(self):
        """Display account information."""
        print("\n" + "="*50)
        print(f"Account Status - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Balance: ${self.account['balance']:.2f}")
        print(f"Equity: ${self.account['equity']:.2f}")
        print(f"Free Margin: ${self.account['free_margin']:.2f}")
        print(f"Used Margin: ${self.account['margin']:.2f}")
        print(f"Margin Level: {self.account['margin_level']:.2f}%")
        print("="*50)

    def get_market_data(self):
        """Fetch OHLC and volume data."""
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 50)
        if rates is None:
            return None
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df

    def get_current_price(self):
        """Get real-time bid, ask, and spread."""
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick:
            return {
                'bid': tick.bid,
                'ask': tick.ask,
                'spread': (tick.ask - tick.bid) / mt5.symbol_info(SYMBOL).point
            }
        return None

    def display_current_position(self):
        """Display market position."""
        price = self.get_current_price()
        if price:
            print("\nCurrent Market Position:")
            print(f"Bid: {price['bid']:.5f}")
            print(f"Ask: {price['ask']:.5f}")
            print(f"Spread: {price['spread']:.1f} points")

    def get_news_sentiment(self):
        """Fetch and analyze news sentiment."""
        try:
            params = {
                'q': 'gold price OR XAUUSD',
                'apiKey': NEWS_API_KEY,
                'language': 'en',
                'from': (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
                'sortBy': 'relevancy'
            }
            response = requests.get(NEWS_ENDPOINT, params=params)
            news = response.json()

            if news['status'] != 'ok' or len(news['articles']) == 0:
                return 0.0

            sentiment_score = 0.0
            for article in news['articles'][:3]:
                text = (article.get('title', '') + ' ' + 
                        article.get('description', '')).lower()
                if any(word in text for word in ['bullish', 'rise', 'increase']):
                    sentiment_score += 0.3
                elif any(word in text for word in ['bearish', 'fall', 'decrease']):
                    sentiment_score -= 0.3

            return sentiment_score / min(len(news['articles']), 3)

        except Exception:
            return 0.0

    def calculate_atr(self, df, period=14):
        """Calculate Average True Range."""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(window=period).mean().iloc[-1]

    def calculate_stochastic(self, df, period=14):
        """Calculate Stochastic Oscillator."""
        low_min = df['low'].rolling(window=period).min()
        high_max = df['high'].rolling(window=period).max()
        df['%K'] = (df['close'] - low_min) / (high_max - low_min) * 100
        return df['%K'].iloc[-1]

    def calculate_adx(self, df, period=14):
        """Calculate ADX and Directional Indicators."""
        tr = self.calculate_atr(df, period)
        plus_dm = df['high'].diff().clip(lower=0)
        minus_dm = -df['low'].diff().clip(upper=0)
        
        atr = df['high'].rolling(period).mean() - df['low'].rolling(period).mean()
        plus_di = 100 * plus_dm.rolling(period).mean() / atr
        minus_di = 100 * minus_dm.rolling(period).mean() / atr
        
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(period).mean()
        
        return adx.iloc[-1], plus_di.iloc[-1], minus_di.iloc[-1]

    def calculate_lot_size(self, confidence, atr):
        """Calculate dynamic lot size."""
        try:
            balance = self.account['balance']
            free_margin = self.account['free_margin']

            if free_margin < 5.0 or balance < MIN_ACCOUNT_BALANCE:
                return 0.0

            base_risk = 0.01 * balance
            risk_factor = 0.5 + (confidence - CONFIDENCE_THRESHOLD) / (1 - CONFIDENCE_THRESHOLD) * 1.5
            risk_per_trade = min(base_risk * risk_factor, MAX_RISK_PER_TRADE * balance)

            tick_value = mt5.symbol_info(SYMBOL).trade_tick_value
            atr_points = atr / mt5.symbol_info(SYMBOL).point
            sl_points = max(atr_points * 1.5, 100)

            lot_size = risk_per_trade / (sl_points * tick_value)
            margin_level = self.account['margin_level']
            if margin_level > 500:
                lot_size *= 1.0
            elif margin_level > 200:
                lot_size *= 0.5
            elif margin_level > 100:
                lot_size *= 0.2
            else:
                lot_size = 0.0

            return max(min(lot_size, 0.1), BASE_LOT_SIZE)

        except Exception:
            return BASE_LOT_SIZE

    def analyze_market(self, df):
        """Analyze market with enhanced strategy."""
        # Calculate indicators
        df['ma_short'] = df['close'].rolling(window=5).mean()
        df['ma_long'] = df['close'].rolling(window=20).mean()
        df['rsi'] = self.calculate_rsi(df['close'])
        df['macd'], df['signal'] = self.calculate_macd(df['close'])
        atr = self.calculate_atr(df)
        stochastic_k = self.calculate_stochastic(df)
        adx, plus_di, minus_di = self.calculate_adx(df)
        
        # Latest values
        current_price = df['close'].iloc[-1]
        ma_short = df['ma_short'].iloc[-1]
        ma_long = df['ma_long'].iloc[-1]
        prev_ma_short = df['ma_short'].iloc[-2]
        prev_ma_long = df['ma_long'].iloc[-2]
        rsi = df['rsi'].iloc[-1]
        macd = df['macd'].iloc[-1]
        signal_line = df['signal'].iloc[-1]
        last_close = df['close'].iloc[-1]
        last_open = df['open'].iloc[-1]
        volume_increase = df['real_volume'].iloc[-1] > df['real_volume'].iloc[-2] if 'real_volume' in df else False

        # Buy conditions
        buy_conditions = [
            ma_short > ma_long,
            prev_ma_short <= prev_ma_long,
            current_price > ma_short,
            rsi > 40,
            macd > signal_line,
            last_close > last_open,
            stochastic_k < 80,
            adx < 25 or plus_di > minus_di
        ]

        # Sell conditions
        sell_conditions = [
            ma_short < ma_long,
            prev_ma_short >= prev_ma_long,
            current_price < ma_short,
            rsi < 40,
            macd < signal_line,
            last_close < last_open,
            stochastic_k > 20,
            (adx < 25 or minus_di > plus_di) and volume_increase
        ]

        buy_count = sum(buy_conditions)
        sell_count = sum(sell_conditions)

        if buy_count >= 5:
            confidence = buy_count / 8
            return 'BUY', confidence, atr
        elif sell_count >= 4:  # Lower threshold for sells
            confidence = sell_count / 8
            return 'SELL', confidence, atr
        return None, 0.0, atr

    def calculate_rsi(self, prices, period=14):
        """Calculate RSI."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def calculate_macd(self, prices, fast=12, slow=26, signal=9):
        """Calculate MACD."""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        return macd, signal_line

    def update_trailing_stop(self, position):
        """Update trailing stop based on ATR."""
        try:
            df = self.get_market_data()
            if df is None:
                return
            atr = self.calculate_atr(df)
            point = mt5.symbol_info(SYMBOL).point
            digits = mt5.symbol_info(SYMBOL).digits
            current_price = mt5.symbol_info_tick(SYMBOL).bid if position.type == mt5.ORDER_TYPE_BUY else mt5.symbol_info_tick(SYMBOL).ask
            trailing_distance = atr * 2 / point

            if position.type == mt5.ORDER_TYPE_BUY:
                new_sl = current_price - trailing_distance * point
                if new_sl > position.sl:
                    request = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "position": position.ticket,
                        "sl": round(new_sl, digits),
                        "tp": position.tp
                    }
                    mt5.order_send(request)
            elif position.type == mt5.ORDER_TYPE_SELL:
                new_sl = current_price + trailing_distance * point
                if new_sl < position.sl:
                    request = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "position": position.ticket,
                        "sl": round(new_sl, digits),
                        "tp": position.tp
                    }
                    mt5.order_send(request)

        except Exception as e:
            print(f"Error updating trailing stop: {str(e)}")

    def monitor_open_positions(self):
        """Monitor and adjust open positions."""
        positions = mt5.positions_get(symbol=SYMBOL)
        if positions:
            for pos in positions:
                self.update_trailing_stop(pos)

    def execute_trade(self, signal, confidence, atr):
        """Execute trade with trailing stop."""
        if confidence < CONFIDENCE_THRESHOLD:
            print(f"Confidence too low: {confidence:.2f}")
            return

        positions = mt5.positions_get(symbol=SYMBOL)
        if positions and len(positions) >= MAX_OPEN_TRADES:
            print("Max open trades reached.")
            return

        if self.trades_today >= MAX_TRADES_PER_DAY:
            print("Max trades per day reached.")
            return

        try:
            tick = mt5.symbol_info_tick(SYMBOL)
            digits = mt5.symbol_info(SYMBOL).digits
            point = mt5.symbol_info(SYMBOL).point
            lot_size = self.calculate_lot_size(confidence, atr)

            if lot_size == 0.0:
                print("Insufficient margin.")
                return

            atr_points = atr / point
            sl_points = max(atr_points * 1.5, 100)
            tp_points = sl_points * 2

            if signal == 'BUY':
                price = tick.ask
                sl = price - sl_points * point
                tp = price + tp_points * point
                order_type = mt5.ORDER_TYPE_BUY
            elif signal == 'SELL':
                price = tick.bid
                sl = price + sl_points * point
                tp = price - tp_points * point
                order_type = mt5.ORDER_TYPE_SELL
            else:
                return

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": round(lot_size, 2),
                "type": order_type,
                "price": price,
                "sl": round(sl, digits),
                "tp": round(tp, digits),
                "deviation": 10,
                "magic": 234000,
                "comment": f"{signal} {confidence:.2f}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_FOK,
            }

            result = mt5.order_send(request)
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"{signal} trade @ {price:.{digits}f} - Lots: {lot_size:.2f} - Confidence: {confidence:.2f}")
                self.trades_today += 1
            else:
                print(f"Trade failed: {result.comment}")

        except Exception as e:
            print(f"Trade error: {str(e)}")

    def countdown_timer(self, seconds):
        """Display countdown timer."""
        print("\nWaiting for next check...")
        for remaining in range(seconds, 0, -1):
            mins, secs = divmod(remaining, 60)
            print(f"\rTime remaining: {mins:02d}:{secs:02d}", end="")
            time.sleep(1)
        print("\nChecking signal...")

    def reset_daily_trades(self):
        """Reset daily trade counter."""
        current_day = datetime.now().day
        if current_day != self.current_day:
            self.trades_today = 0
            self.current_day = current_day

    def run(self):
        """Main trading loop."""
        print("Starting Enhanced Trading Bot...")
        while True:
            try:
                self.reset_daily_trades()
                self.account = self.get_account_status()
                self.display_account_info()
                self.display_current_position()

                if (not self.account or 
                    self.account['balance'] < MIN_ACCOUNT_BALANCE or 
                    self.account['free_margin'] < 5.0):
                    print("Account below minimum!")
                    break

                df = self.get_market_data()
                if df is None:
                    continue

                self.monitor_open_positions()

                signal, confidence, atr = self.analyze_market(df)
                news_sentiment = self.get_news_sentiment()

                if signal == 'BUY' and news_sentiment < -0.2:
                    confidence *= 0.5
                elif signal == 'SELL' and news_sentiment > 0.2:
                    confidence *= 0.5

                if signal and confidence >= CONFIDENCE_THRESHOLD:
                    self.execute_trade(signal, confidence, atr)
                else:
                    print(f"No trade - Signal: {signal}, Confidence: {confidence:.2f}")

                self.countdown_timer(TRADE_INTERVAL)

            except Exception as e:
                print(f"Runtime error: {str(e)}")
                time.sleep(60)

        mt5.shutdown()

if __name__ == "__main__":
    bot = EnhancedTradingBot()
    try:
        bot.run()
    except KeyboardInterrupt:
        print("\nBot stopped by user")
        mt5.shutdown()