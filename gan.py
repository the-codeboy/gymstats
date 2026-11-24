import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import sqlite3

# =============================================================================
# HYPERPARAMETERS - CENTRALIZED CONFIGURATION
# =============================================================================

class Config:
    """Centralized configuration for all GAN hyperparameters"""
    
    # === Data Parameters ===
    DB_PATH = 'people_at_the_gym.db'
    
    # === Model Architecture ===
    N_HOURLY_AVGS = 24 * 7        # Number of hourly averages in context
    N_RECENT_MINUTES = 60 * 2    # Number of recent minute-level points in context
    SEQ_LENGTH = 60 * 16       # Number of future minutes to predict
    NOISE_DIM = 10            # Dimension of input noise
    TIME_FEATURES_DIM = 8     # Number of time-based features
    
    # === Training Parameters ===
    N_EPOCHS = 100000         # Number of training epochs
    BATCH_SIZE = 64           # Batch size for training
    LEARNING_RATE_G = 0.0001  # Generator learning rate
    LEARNING_RATE_D = 0.0001  # Discriminator learning rate
    BETA1 = 0.5               # Adam optimizer beta1
    BETA2 = 0.999             # Adam optimizer beta2
    DAYTIME_ONLY = False      # Only train on daytime data (7am-10pm)
    DAYTIME_START = 7         # Start hour for daytime filtering
    DAYTIME_END = 23          # End hour for daytime filtering
    
    # === Regularization ===
    REAL_LABEL_SMOOTH = 0.9   # Label smoothing for real samples
    FAKE_LABEL_SMOOTH = 0.0   # Label smoothing for fake samples
    GRADIENT_CLIP = 1.0       # Gradient clipping value
    
    # === Gym Schedule (Hardcoded) ===
    WEEKDAY_OPEN = 7.0        # Monday-Friday opening hour
    WEEKDAY_CLOSE = 23.0      # Monday-Friday closing hour
    WEEKEND_OPEN = 10.0       # Saturday-Sunday opening hour
    WEEKEND_CLOSE = 22.0      # Saturday-Sunday closing hour
    
    # === Inference Parameters ===
    NUM_SAMPLES = 5           # Number of samples to average for predictions
    MODEL_PATH = 'models/16H_generator_latest.pth'  # Path to saved generator model
    
    # === Training Management ===
    SAVE_INTERVAL = 1000      # Save models every N epochs (0 to disable)
    RUN_NAME = "16H"          # Training run name (will use timestamp if None)
    MODEL_DIR = 'models'      # Directory to save models
    RESUME_FROM = "16H"       # Run name to resume from (None for new run)
    
    # === Visualization ===
    VIZ_N_DAYS = 7            # Number of days to visualize during training
    VIZ_DPI = 150             # DPI for saved visualizations
    
    @classmethod
    def get_context_length(cls):
        """Calculate total context length"""
        return cls.N_HOURLY_AVGS + cls.N_RECENT_MINUTES
    
    @classmethod
    def get_opening_hours(cls, day_of_week):
        """Get opening/closing hours for a given day of week (0=Monday, 6=Sunday)"""
        if day_of_week < 5:  # Monday-Friday
            return cls.WEEKDAY_OPEN, cls.WEEKDAY_CLOSE
        else:  # Saturday-Sunday
            return cls.WEEKEND_OPEN, cls.WEEKEND_CLOSE
    
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print("\n" + "="*70)
        print("GAN CONFIGURATION")
        print("="*70)
        print(f"Model Architecture:")
        print(f"  Context: {cls.N_HOURLY_AVGS} hourly averages + {cls.N_RECENT_MINUTES} recent minutes")
        print(f"  Total context length: {cls.get_context_length()} + {cls.TIME_FEATURES_DIM} time features")
        print(f"  Prediction length: {cls.SEQ_LENGTH} minutes ({cls.SEQ_LENGTH/60:.1f} hours)")
        print(f"  Noise dimension: {cls.NOISE_DIM}")
        print(f"\nTraining:")
        print(f"  Epochs: {cls.N_EPOCHS}")
        print(f"  Batch size: {cls.BATCH_SIZE}")
        print(f"  Learning rates: G={cls.LEARNING_RATE_G}, D={cls.LEARNING_RATE_D}")
        print(f"  Daytime only: {cls.DAYTIME_ONLY}")
        print(f"  Save interval: every {cls.SAVE_INTERVAL} epochs")
        print(f"\nGym Schedule:")
        print(f"  Weekdays (Mon-Fri): {int(cls.WEEKDAY_OPEN):02d}:00 - {int(cls.WEEKDAY_CLOSE):02d}:00")
        print(f"  Weekends (Sat-Sun): {int(cls.WEEKEND_OPEN):02d}:00 - {int(cls.WEEKEND_CLOSE):02d}:00")
        print(f"\nInference:")
        print(f"  Averaging {cls.NUM_SAMPLES} samples per prediction")
        print(f"  Model path: {cls.MODEL_PATH}")
        print("="*70 + "\n")

# =============================================================================

if torch.backends.mps.is_available() and torch.backends.mps.is_built():
    device = torch.device("mps")
    print("Using Apple Silicon GPU (MPS)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    if torch.version.hip is not None:
        print(f"Using AMD GPU (ROCm) - {torch.cuda.get_device_name(0)}")
    else:
        print(f"Using NVIDIA GPU (CUDA) - {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("Using CPU")


def load_db_data(db_path='people_at_the_gym.db', max_gap_hours=6):
    """Load time series data from SQLite database and resample to 1-minute intervals
    
    Gaps are forward-filled if:
    - Gap is under 30 minutes, OR
    - Gap is under 15 hours AND the value before the gap is 0 (gym was closed)
    
    Returns normalized data, min/max for denormalization, timestamps, and a validity mask
    """
    # Connect to database and load data
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT timestamp, people FROM gym ORDER BY timestamp", conn)
    conn.close()
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    
    # Remove duplicate timestamps (keep last value if duplicates exist)
    df = df[~df.index.duplicated(keep='last')]
    
    # Resample to 1-minute intervals, taking the last value in each minute bin
    # This handles data that's not sampled at exact minute boundaries
    df_resampled = df.resample('1min').last()
    
    # Smart forward-fill with two rules:
    # 1. Always fill gaps under 30 minutes
    # 2. Fill gaps under 15 hours if the last value before the gap was 0
    
    # First, forward-fill up to 30 minutes for all gaps
    df_filled = df_resampled.ffill(limit=30)
    
    # Now handle longer gaps (up to 15 hours) where gym was closed (value = 0)
    # Create a mask where the last valid value was 0
    last_valid = df_resampled['people'].ffill()
    was_closed = last_valid == 0
    
    # Forward-fill up to 900 minutes (15 hours) only where gym was closed
    # We use a temporary series that only has values where was_closed is True
    temp_series = df_resampled['people'].copy()
    temp_series[~was_closed] = np.nan  # Set non-closed periods to NaN so they don't get filled
    temp_filled = temp_series.ffill(limit=900)
    
    # Update df_filled with the extended fills where gym was closed
    # Only fill positions that are still NaN in df_filled and were filled in temp_filled
    still_nan_mask = df_filled['people'].isna()
    df_filled.loc[still_nan_mask & temp_filled.notna(), 'people'] = temp_filled[still_nan_mask & temp_filled.notna()]
    
    # Backward-fill any remaining NaNs at the start (with 30 minute limit)
    df_filled = df_filled.bfill(limit=30)
    
    # Create validity mask (True where data exists or was filled)
    valid_mask = ~df_filled['people'].isna()
    
    # For remaining NaNs (gaps that don't meet our criteria), fill with 0 temporarily
    # These will be excluded from training using the mask
    df_filled = df_filled.fillna(0)
    
    # Get the data array
    data = df_filled['people'].values.astype(np.float32)
    timestamps = df_filled.index
    
    # Store min/max for denormalization later (only from valid data)
    valid_data = data[valid_mask.values]
    data_min = valid_data.min()
    data_max = valid_data.max()
    
    # Normalize to [-1, 1] (for tanh output)
    normalized = 2 * (data - data_min) / (data_max - data_min) - 1
    
    # Count valid data points
    n_valid = valid_mask.sum()
    n_invalid = (~valid_mask).sum()
    
    print(f"Original data points: {len(df)}")
    print(f"Resampled to 1-minute intervals: {len(data)} data points")
    print(f"Valid data points (filled gaps <30min or <15h when closed): {n_valid} ({100*n_valid/len(data):.1f}%)")
    print(f"Invalid data points (larger gaps): {n_invalid} ({100*n_invalid/len(data):.1f}%)")
    print(f"Data range: [{data_min:.1f}, {data_max:.1f}]")
    
    return normalized, data_min, data_max, timestamps, valid_mask.values


def infer_opening_hours_for_day(data, timestamps, target_date, threshold=5):
    """Infer gym opening and closing times for a specific day
    
    Args:
        data: Denormalized people count data
        timestamps: DatetimeIndex corresponding to data
        target_date: Date (as pandas.Timestamp) to infer opening hours for
        threshold: People count threshold below which gym is considered closed
    
    Returns:
        Tuple of (open_time, close_time) in hours, or None if cannot be determined
    """
    # Find data for this specific day
    day_mask = timestamps.normalize() == target_date.normalize()
    day_data = data[day_mask]
    day_timestamps = timestamps[day_mask]
    
    if len(day_data) == 0:
        return None
    
    # Find when gym is "open" (people count > threshold)
    is_open = day_data > threshold
    
    # Find first time gym opens (first point above threshold)
    open_indices = np.where(is_open)[0]
    if len(open_indices) == 0:
        return None
    
    first_open_idx = open_indices[0]
    open_time = day_timestamps[first_open_idx].hour + day_timestamps[first_open_idx].minute / 60.0
    
    # Round to nearest 0.5 hour
    open_time = round(open_time * 2) / 2
    
    # Find last time gym closes (last point above threshold, then add buffer)
    last_open_idx = open_indices[-1]
    close_time = day_timestamps[last_open_idx].hour + day_timestamps[last_open_idx].minute / 60.0
    
    # Add 0.5-1 hour buffer for people leaving after closing
    close_time = min(24.0, close_time - 0.5)
    
    # Round to nearest 0.5 hour
    close_time = round(close_time * 2) / 2
    
    return (open_time, close_time)


def create_opening_hours_lookup(data, timestamps, threshold=10):
    """Create a lookup dictionary of opening hours for each day in the dataset
    
    Args:
        data: Denormalized people count data
        timestamps: DatetimeIndex corresponding to data
        threshold: People count threshold below which gym is considered closed
    
    Returns:
        Dictionary mapping date strings (YYYY-MM-DD) to (open_time, close_time) tuples
    """
    opening_hours_lookup = {}
    
    # Get all unique dates
    dates = timestamps.normalize().unique()
    
    for date in dates:
        hours = infer_opening_hours_for_day(data, timestamps, date, threshold)
        if hours is not None:
            date_str = date.strftime('%Y-%m-%d')
            opening_hours_lookup[date_str] = hours
    
    return opening_hours_lookup


def visualize_day(db_path='people_at_the_gym.db', date_str=None, max_gap_hours=6):
    """Visualize gym attendance data for a specific day
    
    Args:
        db_path: Path to SQLite database
        date_str: Date to visualize in format 'YYYY-MM-DD'. If None, shows most recent day
        max_gap_hours: Maximum gap hours for forward filling
    """
    # Load data
    data, data_min, data_max, timestamps, valid_mask = load_db_data(db_path, max_gap_hours)
    
    # Denormalize data
    denormalized = (data + 1) / 2 * (data_max - data_min) + data_min
    
    # If no date specified, use the most recent day with data
    if date_str is None:
        target_date = timestamps[-1].normalize()
        date_str = target_date.strftime('%Y-%m-%d')
    else:
        target_date = pd.Timestamp(date_str).normalize()
    
    # Find indices for the specified day
    day_mask = timestamps.normalize() == target_date
    day_indices = np.where(day_mask)[0]
    
    if len(day_indices) == 0:
        available_dates = sorted(timestamps.normalize().unique())
        print(f"No data found for {date_str}")
        print(f"Available dates: {available_dates[0].strftime('%Y-%m-%d')} to {available_dates[-1].strftime('%Y-%m-%d')}")
        return
    
    # Extract day data
    day_start = day_indices[0]
    day_end = day_indices[-1] + 1
    day_data = denormalized[day_start:day_end]
    day_valid_mask = valid_mask[day_start:day_end]
    day_timestamps = timestamps[day_start:day_end]
    
    # Create time axis in minutes from midnight
    time_minutes = [(ts.hour * 60 + ts.minute) for ts in day_timestamps]
    
    # Plot
    fig, ax = plt.subplots(figsize=(16, 6))
    
    # Plot valid data
    valid_time = [t for t, v in zip(time_minutes, day_valid_mask) if v]
    valid_data = [d for d, v in zip(day_data, day_valid_mask) if v]
    ax.plot(valid_time, valid_data, 'b-', linewidth=2, label='Valid data', alpha=0.8)
    
    # Plot invalid data (from large gaps) in red
    invalid_time = [t for t, v in zip(time_minutes, day_valid_mask) if not v]
    invalid_data = [d for d, v in zip(day_data, day_valid_mask) if not v]
    if invalid_data:
        ax.scatter(invalid_time, invalid_data, c='red', s=20, label=f'Invalid (gap > {max_gap_hours}h)', alpha=0.6, zorder=5)
    
    # Formatting
    ax.set_title(f'Gym Attendance - {date_str}', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time (minutes from midnight)', fontsize=12)
    ax.set_ylabel('People count', fontsize=12)
    ax.set_xlim(0, 24 * 60)
    ax.set_ylim(0, max(210, day_data.max() + 10) if len(day_data) > 0 else 210)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    
    # Add hour markers
    for hour in range(0, 25, 2):
        ax.axvline(x=hour * 60, color='gray', linestyle=':', alpha=0.3)
        ax.text(hour * 60, ax.get_ylim()[1] * 0.98, f'{hour:02d}:00', 
               rotation=90, va='top', ha='right', fontsize=9, alpha=0.7)
    
    # Add statistics text
    valid_points = sum(day_valid_mask)
    total_points = len(day_valid_mask)
    stats_text = f'Valid points: {valid_points}/{total_points} ({100*valid_points/total_points:.1f}%)'
    if valid_data:
        stats_text += f'\nMin: {min(valid_data):.0f}, Max: {max(valid_data):.0f}, Avg: {np.mean(valid_data):.1f}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
           fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    filename = f'gym_data_{date_str}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to '{filename}'")
    plt.show()


# Generate training samples from real data with multi-resolution context
def generate_real_data_samples(data, timestamps, n_samples, seq_length, n_hourly_avgs=6, n_recent_minutes=30, 
                               valid_indices=None, opening_hours_lookup=None):
    """Extract random windows from the real data with multi-resolution context
    
    Args:
        data: Full time series data (1 point per minute)
        timestamps: DatetimeIndex corresponding to data
        n_samples: Number of samples to generate
        seq_length: Number of future points to predict
        n_hourly_avgs: Number of hourly averages to include (e.g., 6 = last 6 hours)
        n_recent_minutes: Number of recent minute-level points to include
        valid_indices: Pre-computed list of valid starting indices (for efficiency)
        opening_hours_lookup: Dict mapping date strings (YYYY-MM-DD) to (open_time, close_time) tuples,
                            or a single tuple (open_time, close_time) to use for all days
    
    Returns: 
        contexts: Multi-resolution context (hourly averages + recent minutes)
        targets: Next points to predict
        time_features: [hour_of_day, is_weekday, is_weekend, sin_day_of_week, cos_day_of_week, 
                       day_of_year, time_until_open, time_until_close]
    """
    contexts = []
    targets = []
    time_features = []
    
    # We need enough history for hourly averages plus recent minutes
    min_start = n_hourly_avgs * 60 + n_recent_minutes
    max_start = len(data) - seq_length
    
    if max_start < min_start:
        raise ValueError(f"Not enough data! Need at least {min_start + seq_length} points, have {len(data)}")
    
    # Use provided valid indices or all indices
    if valid_indices is None:
        valid_indices = list(range(min_start, max_start))
    
    for _ in range(n_samples):
        # Random starting point from valid indices
        start_idx = valid_indices[np.random.randint(0, len(valid_indices))]
        
        # Extract time features from the prediction point
        timestamp = timestamps[start_idx]
        
        # Hour of day (0-23) normalized to [0, 1]
        hour_of_day = timestamp.hour / 23.0
        
        # Day of week with better encoding
        dow = timestamp.dayofweek  # 0=Monday, 6=Sunday
        is_weekday = 1.0 if dow < 5 else 0.0  # Monday-Friday
        is_weekend = 1.0 if dow >= 5 else 0.0  # Saturday-Sunday
        
        # Cyclical encoding of day of week (preserves Monday=0 being close to Sunday=6)
        sin_dow = np.sin(2 * np.pi * dow / 7)
        cos_dow = np.cos(2 * np.pi * dow / 7)
        
        # Day of year (includes month info with more precision)
        day_of_year = timestamp.dayofyear / 365.0  # Normalized to [0, 1]
        
        # Opening/closing time features
        # Check if we have opening hours for this specific date or use provided default
        date_str = timestamp.strftime('%Y-%m-%d')
        open_time = None
        close_time = None
        
        if opening_hours_lookup is not None:
            if isinstance(opening_hours_lookup, dict):
                # Lookup by specific date
                if date_str in opening_hours_lookup:
                    open_time, close_time = opening_hours_lookup[date_str]
            elif isinstance(opening_hours_lookup, tuple) and len(opening_hours_lookup) == 2:
                # Fixed opening hours provided
                open_time, close_time = opening_hours_lookup
        
        if open_time is not None and close_time is not None:
            current_time = timestamp.hour + timestamp.minute / 60.0
            
            # Time until opening (negative if already open, 0 if closed and won't open today)
            if current_time < open_time:
                time_until_open = (open_time - current_time) / 24.0  # Normalize to [0, 1]
            else:
                time_until_open = -1.0  # Already open
            
            # Time until closing (negative if already closed, 0 if not open yet)
            if current_time < close_time:
                time_until_close = (close_time - current_time) / 24.0  # Normalize to [0, 1]
            else:
                time_until_close = -1.0  # Already closed
        else:
            time_until_open = 0.0
            time_until_close = 0.0
        
        time_feat = np.array([
            hour_of_day, is_weekday, is_weekend, sin_dow, cos_dow, 
            day_of_year, time_until_open, time_until_close
        ], dtype=np.float32)
        
        # Extract hourly averages (go back n_hourly_avgs hours)
        hourly_avgs = []
        for h in range(n_hourly_avgs, 0, -1):  # From oldest to most recent hour
            hour_start = start_idx - h * 60
            hour_end = start_idx - (h - 1) * 60
            hourly_avg = np.mean(data[hour_start:hour_end])
            hourly_avgs.append(hourly_avg)
        
        # Extract recent minutes (high resolution)
        recent_minutes = data[start_idx - n_recent_minutes:start_idx]
        
        # Combine: hourly averages + recent minutes
        context = np.concatenate([hourly_avgs, recent_minutes])
        
        # Extract target (future points to predict)
        target = data[start_idx:start_idx + seq_length]
        
        contexts.append(context)
        targets.append(target)
        time_features.append(time_feat)
    
    return np.array(contexts, dtype=np.float32), np.array(targets, dtype=np.float32), np.array(time_features, dtype=np.float32)


# Improved Generator with better architecture
class Generator(nn.Module):
    def __init__(self, noise_dim, context_length, output_length, time_features_dim=8):
        super(Generator, self).__init__()
        # Takes noise + context (previous points) + time features as input
        input_dim = noise_dim + context_length + time_features_dim
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, output_length),
            nn.Tanh()
        )
    
    def forward(self, noise, context, time_features):
        # Concatenate noise + context + time features
        x = torch.cat([noise, context, time_features], dim=1)
        return self.model(x)


# Improved Discriminator with better architecture
class Discriminator(nn.Module):
    def __init__(self, context_length, seq_length, time_features_dim=8):
        super(Discriminator, self).__init__()
        # Takes context + predicted/real sequence + time features as input
        input_dim = context_length + seq_length + time_features_dim
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, context, sequence, time_features):
        # Concatenate context + sequence + time features
        x = torch.cat([context, sequence, time_features], dim=1)
        return self.model(x)


def train_gan(data, timestamps, valid_mask, n_epochs=None, batch_size=None, n_hourly_avgs=None, n_recent_minutes=None, 
              seq_length=None, noise_dim=None, daytime_only=None, daytime_start=None, daytime_end=None, data_min=0, data_max=200,
              save_interval=None, run_name=None, model_dir=None, generator_checkpoint=None, discriminator_checkpoint=None):
    """Train the GAN on real data
    
    Args:
        data: Normalized time series data (1 point per minute)
        timestamps: DatetimeIndex corresponding to data
        valid_mask: Boolean array indicating which data points are valid (no large gaps)
        n_epochs: Number of training epochs (defaults to Config.N_EPOCHS)
        batch_size: Batch size (defaults to Config.BATCH_SIZE)
        n_hourly_avgs: Number of hourly averages in context (defaults to Config.N_HOURLY_AVGS)
        n_recent_minutes: Number of recent minute-level points in context (defaults to Config.N_RECENT_MINUTES)
        seq_length: Number of future points to predict (defaults to Config.SEQ_LENGTH)
        noise_dim: Dimension of random noise input (defaults to Config.NOISE_DIM)
        daytime_only: If True, only train on daytime samples (defaults to Config.DAYTIME_ONLY)
        daytime_start: Start hour for daytime (defaults to Config.DAYTIME_START)
        daytime_end: End hour for daytime (defaults to Config.DAYTIME_END)
        data_min, data_max: For denormalizing data to infer opening hours
        save_interval: Save models and visualization every N epochs (defaults to Config.SAVE_INTERVAL)
        run_name: Name for this training run (defaults to Config.RUN_NAME)
        model_dir: Directory to save models and visualizations (defaults to Config.MODEL_DIR)
        generator_checkpoint: Path to generator checkpoint to resume from
        discriminator_checkpoint: Path to discriminator checkpoint to resume from
    """
    
    # Apply defaults from Config
    if n_epochs is None: n_epochs = Config.N_EPOCHS
    if batch_size is None: batch_size = Config.BATCH_SIZE
    if n_hourly_avgs is None: n_hourly_avgs = Config.N_HOURLY_AVGS
    if n_recent_minutes is None: n_recent_minutes = Config.N_RECENT_MINUTES
    if seq_length is None: seq_length = Config.SEQ_LENGTH
    if noise_dim is None: noise_dim = Config.NOISE_DIM
    if daytime_only is None: daytime_only = Config.DAYTIME_ONLY
    if daytime_start is None: daytime_start = Config.DAYTIME_START
    if daytime_end is None: daytime_end = Config.DAYTIME_END
    if save_interval is None: save_interval = Config.SAVE_INTERVAL
    if run_name is None: run_name = Config.RUN_NAME
    if model_dir is None: model_dir = Config.MODEL_DIR
    
    # Create model directory if it doesn't exist
    import os
    if save_interval > 0:
        os.makedirs(model_dir, exist_ok=True)
        if run_name is None:
            import datetime
            run_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Models will be saved to '{model_dir}/' with run name '{run_name}'")
    
    # Infer opening hours from the data for each day
    print("Inferring gym opening hours from data (per day)...")
    denormalized_data = (data + 1) / 2 * (data_max - data_min) + data_min
    opening_hours_lookup = create_opening_hours_lookup(denormalized_data, timestamps)
    
    print(f"Inferred opening hours for {len(opening_hours_lookup)} days")
    
    # Show a sample of inferred opening hours
    sample_dates = list(opening_hours_lookup.keys())[:7]
    if sample_dates:
        print("Sample of inferred opening hours:")
        for date_str in sample_dates:
            open_time, close_time = opening_hours_lookup[date_str]
            open_h, open_m = int(open_time), int((open_time % 1) * 60)
            close_h, close_m = int(close_time), int((close_time % 1) * 60)
            day_of_week = pd.Timestamp(date_str).strftime('%A')
            print(f"  {date_str} ({day_of_week}): {open_h:02d}:{open_m:02d} - {close_h:02d}:{close_m:02d}")
    
    # Pre-compute valid indices ONCE (this is the key optimization)
    min_start = n_hourly_avgs * 60 + n_recent_minutes
    max_start = len(data) - seq_length
    
    # Find days with invalid opening times (gym open before 7 AM) or no opening times
    print("Checking for days with invalid or missing opening times...")
    invalid_dates = set()
    for date_str, (open_time, close_time) in opening_hours_lookup.items():
        if open_time < 7.0:  # Gym opened before 7 AM
            invalid_dates.add(date_str)
            print(f"  Excluding training samples from {date_str}: opening time {open_time:.1f}h is before 7 AM")
    
    if invalid_dates:
        print(f"Found {len(invalid_dates)} days with invalid opening times (will exclude from training)")
    
    print("Pre-computing valid indices (excluding data gaps, invalid dates, and days without opening times)...")
    valid_indices = []
    excluded_invalid_dates = 0
    excluded_no_opening_times = 0
    
    for idx in range(min_start, max_start):
        # Check that all required context and target data is valid
        context_start = idx - n_hourly_avgs * 60 - n_recent_minutes
        target_end = idx + seq_length
        
        # All data points in the required window must be valid
        if np.all(valid_mask[context_start:target_end]):
            # Check if this sample is from a day with invalid opening times or no opening times
            sample_date_str = timestamps[idx].strftime('%Y-%m-%d')
            if sample_date_str in invalid_dates:
                excluded_invalid_dates += 1
                continue  # Skip this sample
            
            # Exclude days without opening times in the lookup
            if sample_date_str not in opening_hours_lookup:
                excluded_no_opening_times += 1
                continue  # Skip this sample
            
            # Additional daytime filter if requested
            if daytime_only:
                hour = timestamps[idx].hour
                if daytime_start <= hour < daytime_end:
                    valid_indices.append(idx)
            else:
                valid_indices.append(idx)
    
    if len(valid_indices) == 0:
        raise ValueError("No valid training samples found! Check your data for large gaps.")
    
    if daytime_only:
        print(f"Using {len(valid_indices)} valid daytime samples (no gaps in context/target windows)")
    else:
        print(f"Using {len(valid_indices)} valid samples (no gaps in context/target windows)")
    total_excluded = max_start - min_start - len(valid_indices)
    print(f"Excluded {total_excluded} samples total:")
    print(f"  - {excluded_invalid_dates} from days with invalid opening times (< 7 AM)")
    print(f"  - {excluded_no_opening_times} from days without opening times")
    print(f"  - {total_excluded - excluded_invalid_dates - excluded_no_opening_times} from data gaps or daytime filter")
    
    # Calculate total context length
    context_length = n_hourly_avgs + n_recent_minutes
    
    # Initialize models and move to device
    gen = Generator(noise_dim, context_length, seq_length).to(device)
    disc = Discriminator(context_length, seq_length).to(device)
    
    # Load checkpoints if provided
    start_epoch = 0
    if generator_checkpoint is not None and discriminator_checkpoint is not None:
        print(f"Loading generator checkpoint from {generator_checkpoint}")
        gen.load_state_dict(torch.load(generator_checkpoint, map_location=device, weights_only=True))
        print(f"Loading discriminator checkpoint from {discriminator_checkpoint}")
        disc.load_state_dict(torch.load(discriminator_checkpoint, map_location=device, weights_only=True))
        print("Checkpoints loaded successfully")
    
    # Optimizers with better learning rates
    g_optimizer = optim.Adam(gen.parameters(), lr=0.0001, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(disc.parameters(), lr=0.0001, betas=(0.5, 0.999))
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Label smoothing for better training stability
    real_label_smooth = 0.9
    fake_label_smooth = 0.0
    
    print("Starting training...")
    # Training loop
    for epoch in range(n_epochs):
        # Generate real data (context + targets) from actual data
        # Pass pre-computed valid_indices and opening_hours_lookup for efficiency
        real_contexts, real_targets, time_feats = generate_real_data_samples(
            data, timestamps, batch_size, seq_length, n_hourly_avgs, n_recent_minutes, valid_indices, opening_hours_lookup
        )
        real_contexts = torch.tensor(real_contexts, dtype=torch.float32, device=device)
        real_targets = torch.tensor(real_targets, dtype=torch.float32, device=device)
        time_feats = torch.tensor(time_feats, dtype=torch.float32, device=device)
        real_labels = torch.full((batch_size, 1), real_label_smooth, dtype=torch.float32, device=device)
        
        # Generate fake data
        noise = torch.randn(batch_size, noise_dim, dtype=torch.float32, device=device)
        fake_targets = gen(noise, real_contexts, time_feats)
        fake_labels = torch.zeros(batch_size, 1) + fake_label_smooth  # Label smoothing
        
        # Train Discriminator
        d_optimizer.zero_grad()
        
        # Fake labels
        fake_labels = torch.full((batch_size, 1), fake_label_smooth, dtype=torch.float32, device=device)
        
        # Real data loss
        real_output = disc(real_contexts, real_targets, time_feats)
        d_real_loss = criterion(real_output, real_labels)
        
        # Fake data loss
        fake_output = disc(real_contexts, fake_targets.detach(), time_feats)
        d_fake_loss = criterion(fake_output, fake_labels)
        
        # Total discriminator loss
        d_loss = d_real_loss + d_fake_loss
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)  # Gradient clipping
        d_optimizer.step()
        
        # Train Generator
        for _ in range(1):
            g_optimizer.zero_grad()
            
            # Generate new fake data
            noise = torch.randn(batch_size, noise_dim, dtype=torch.float32, device=device)
            fake_targets = gen(noise, real_contexts, time_feats)
            
            # Generator tries to fool discriminator
            fake_output = disc(real_contexts, fake_targets, time_feats)
            g_labels = torch.ones(batch_size, 1, dtype=torch.float32, device=device)
            g_loss = criterion(fake_output, g_labels)  # Want discriminator to think it's real
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)  # Gradient clipping
            g_optimizer.step()
        
        # Print progress
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{n_epochs}], D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}')
        
        # Save models and generate visualization periodically
        if save_interval > 0 and (epoch + 1) % save_interval == 0:
            import os
            print(f'\nSaving checkpoint at epoch {epoch+1}...')
            
            # Save generator
            gen_path = os.path.join(model_dir, f'{run_name}_generator_epoch{epoch+1}.pth')
            torch.save(gen.state_dict(), gen_path)
            
            # Save discriminator
            disc_path = os.path.join(model_dir, f'{run_name}_discriminator_epoch{epoch+1}.pth')
            torch.save(disc.state_dict(), disc_path)
            
            # Also save as "latest" checkpoint
            gen_latest_path = os.path.join(model_dir, f'{run_name}_generator_latest.pth')
            disc_latest_path = os.path.join(model_dir, f'{run_name}_discriminator_latest.pth')
            torch.save(gen.state_dict(), gen_latest_path)
            torch.save(disc.state_dict(), disc_latest_path)
            
            # Generate and save visualization
            viz_path = os.path.join(model_dir, f'{run_name}_epoch{epoch+1}_predictions.png')
            viz_latest_path = os.path.join(model_dir, f'{run_name}_latest_predictions.png')
            print(f'Generating visualization...')
            
            # Temporarily set generator to eval mode for visualization
            gen.eval()
            with torch.no_grad():
                visualize_results(gen, data, timestamps, data_min, data_max,
                                n_hourly_avgs=n_hourly_avgs,
                                n_recent_minutes=n_recent_minutes,
                                seq_length=seq_length, 
                                noise_dim=noise_dim,
                                opening_hours_lookup=opening_hours_lookup,
                                n_days=3,  # Save time by only visualizing 2 days
                                save_path=viz_path,
                                show_plot=False)  # Don't display, just save
                
                # Also save as latest visualization (copy the same plot)
                import shutil
                shutil.copy2(viz_path, viz_latest_path)
            gen.train()  # Set back to train mode
            
            print(f'Checkpoint saved: {gen_path}, {disc_path}')
            print(f'Latest checkpoint: {gen_latest_path}, {disc_latest_path}')
            print(f'Visualization saved: {viz_path}, {viz_latest_path}\n')
    
    return gen, disc, opening_hours_lookup


def visualize_results(gen, data, timestamps, data_min, data_max, n_hourly_avgs=None, n_recent_minutes=None, 
                     seq_length=None, noise_dim=None, n_days=None, prediction_interval_minutes=None, 
                     opening_hours_lookup=None, save_path='gan_daily_predictions.png', show_plot=False):
    """Generate and plot full-day predictions with regular forecast intervals
    
    Args:
        gen: Trained generator model
        data: Normalized time series data
        timestamps: DatetimeIndex for the data
        data_min, data_max: For denormalization
        n_hourly_avgs: Context parameters (defaults to Config.N_HOURLY_AVGS)
        n_recent_minutes: Context parameters (defaults to Config.N_RECENT_MINUTES)
        seq_length: Number of future points to predict (defaults to Config.SEQ_LENGTH)
        noise_dim: Noise dimension for generator (defaults to Config.NOISE_DIM)
        n_days: Number of different days to visualize (defaults to Config.VIZ_N_DAYS)
        prediction_interval_minutes: Not used (kept for compatibility)
        opening_hours_lookup: Optional dict mapping dates to opening hours, or tuple of (open, close)
        save_path: Path to save the visualization
        show_plot: Whether to display the plot (set False to just save)
    """
    # Apply defaults from Config
    if n_hourly_avgs is None: n_hourly_avgs = Config.N_HOURLY_AVGS
    if n_recent_minutes is None: n_recent_minutes = Config.N_RECENT_MINUTES
    if seq_length is None: seq_length = Config.SEQ_LENGTH
    if noise_dim is None: noise_dim = Config.NOISE_DIM
    if n_days is None: n_days = Config.VIZ_N_DAYS
    
    gen.eval()
    
    # Denormalize helper
    def denormalize(normalized_data):
        return (normalized_data + 1) / 2 * (data_max - data_min) + data_min
    
    # Find valid starting days (need enough history)
    min_start = n_hourly_avgs * 60 + n_recent_minutes
    minutes_per_day = 24 * 60
    
    # Find days with data
    unique_dates = timestamps[min_start:].normalize().unique()
    
    # Filter out days with invalid opening times (before 7 AM) or no opening times
    valid_dates = []
    if opening_hours_lookup is not None and isinstance(opening_hours_lookup, dict):
        for date in unique_dates:
            date_str = pd.Timestamp(date).strftime('%Y-%m-%d')
            if date_str in opening_hours_lookup:
                open_time, close_time = opening_hours_lookup[date_str]
                if open_time >= 7.0:  # Only include days with valid opening times
                    valid_dates.append(date)
            # Days without opening hours info are excluded (not in the lookup)
    else:
        valid_dates = unique_dates.tolist()
    
    if len(valid_dates) < n_days:
        n_days = len(valid_dates)
        print(f"Only {n_days} complete days with valid opening times available")
    
    # Select random days to visualize
    #selected_dates = np.random.choice(valid_dates, size=min(n_days, len(valid_dates)), replace=False)
    # Temporary hardcoded dates for testing
    selected_dates = [pd.Timestamp('2025-09-22'), pd.Timestamp('2025-09-23'), pd.Timestamp('2025-09-24'), pd.Timestamp('2025-09-25'), pd.Timestamp('2025-09-26'), pd.Timestamp('2025-09-27'), pd.Timestamp('2025-09-28')]
    n_days = len(selected_dates)

    fig, axes = plt.subplots(n_days, 1, figsize=(20, 6 * n_days))
    if n_days == 1:
        axes = [axes]
    
    with torch.no_grad():
        for day_idx, selected_date in enumerate(selected_dates):
            ax = axes[day_idx]
            
            # Get the start of this day
            day_mask = timestamps.normalize() == selected_date
            day_indices = np.where(day_mask)[0]
            
            if len(day_indices) == 0:
                continue
            
            day_start = day_indices[0]
            day_end = min(day_start + minutes_per_day, len(data))
            
            # Plot real data for the whole day
            day_data = denormalize(data[day_start:day_end])
            time_minutes = np.arange(len(day_data))
            ax.plot(time_minutes, day_data, 'b-', linewidth=2, label='Real data', alpha=0.7)
            
            # Determine gym opening/closing times from Config
            dow = selected_date.dayofweek
            open_time, close_time = Config.get_opening_hours(dow)
            
            # Find prediction starting point (gym opening time)
            opening_time = selected_date + pd.Timedelta(hours=open_time)
            opening_mask = timestamps >= opening_time
            opening_indices = np.where(opening_mask & day_mask)[0]
            
            if len(opening_indices) == 0 or opening_indices[0] < min_start:
                # Can't start from opening time, skip this day's prediction
                continue
            
            # Start prediction from gym opening
            pred_idx = opening_indices[0]
            pred_start_minute = pred_idx - day_start
            
            # Calculate minutes until gym closes
            close_time_minutes = int(close_time * 60)
            current_time_minutes = pred_start_minute
            minutes_until_close = close_time_minutes - current_time_minutes
            
            if minutes_until_close <= 0:
                continue
            
            # Chain predictions until closing time
            all_predictions = []
            all_pred_times = []
            current_pred_idx = pred_idx
            current_minute = pred_start_minute
            
            # Extract initial context
            hourly_avgs = []
            for h in range(n_hourly_avgs, 0, -1):
                hour_start = current_pred_idx - h * 60
                hour_end = current_pred_idx - (h - 1) * 60
                hourly_avg = np.mean(data[hour_start:hour_end])
                hourly_avgs.append(hourly_avg)
            
            recent_minutes = data[current_pred_idx - n_recent_minutes:current_pred_idx]
            current_context = np.concatenate([hourly_avgs, recent_minutes])
            
            while current_minute < close_time_minutes:
                # Determine how many minutes to predict (up to seq_length or until close)
                minutes_remaining = close_time_minutes - current_minute
                predict_length = min(seq_length, minutes_remaining)
                
                if predict_length <= 0:
                    break
                
                # Extract time features for current prediction point
                current_timestamp = timestamps[current_pred_idx]
                hour_of_day = current_timestamp.hour / 23.0
                current_dow = current_timestamp.dayofweek
                is_weekday = 1.0 if current_dow < 5 else 0.0
                is_weekend = 1.0 if current_dow >= 5 else 0.0
                sin_dow = np.sin(2 * np.pi * current_dow / 7)
                cos_dow = np.cos(2 * np.pi * current_dow / 7)
                day_of_year = current_timestamp.dayofyear / 365.0
                
                # Use hardcoded opening hours
                current_time_in_hours = current_timestamp.hour + current_timestamp.minute / 60.0
                time_until_open = (open_time - current_time_in_hours) / 24.0 if current_time_in_hours < open_time else -1.0
                time_until_close_feat = (close_time - current_time_in_hours) / 24.0 if current_time_in_hours < close_time else -1.0
                
                time_feat = np.array([[
                    hour_of_day, is_weekday, is_weekend, sin_dow, cos_dow,
                    day_of_year, time_until_open, time_until_close_feat
                ]], dtype=np.float32)
                
                # Generate prediction
                context_tensor = torch.tensor(current_context, dtype=torch.float32, device=device).unsqueeze(0)
                time_feat_tensor = torch.tensor(time_feat, dtype=torch.float32, device=device)
                noise = torch.randn(1, noise_dim, dtype=torch.float32, device=device)
                prediction = gen(noise, context_tensor, time_feat_tensor).cpu().numpy()[0]
                prediction = prediction[:predict_length]  # Only use what we need
                prediction_denorm = denormalize(prediction)
                
                # Store predictions
                all_predictions.extend(prediction_denorm.tolist())
                pred_times = np.arange(current_minute, current_minute + predict_length)
                all_pred_times.extend(pred_times.tolist())
                
                # Update for next iteration
                current_minute += predict_length
                
                # If we've reached the end or predicted enough, stop
                if predict_length < seq_length or current_minute >= close_time_minutes:
                    break
                
                # Update context for next prediction
                normalized_predictions = 2 * (prediction_denorm - data_min) / (data_max - data_min) - 1
                context_update_length = min(len(normalized_predictions), n_recent_minutes)
                new_recent = np.concatenate([
                    current_context[n_hourly_avgs + context_update_length:],
                    normalized_predictions[-context_update_length:]
                ])
                
                new_hourly = current_context[:n_hourly_avgs].copy()
                if len(normalized_predictions) >= 60:
                    new_hourly[-1] = np.mean(normalized_predictions[-60:])
                
                current_context = np.concatenate([new_hourly, new_recent])
                current_pred_idx += predict_length
            
            # Plot the chained prediction as one continuous line
            if len(all_predictions) > 0:
                ax.plot(all_pred_times, all_predictions, 'r-', linewidth=2.5, 
                       label=f'Chained GAN Prediction (from {int(open_time):02d}:00)', alpha=0.8)
            
            # Add opening/closing hour markers (using hardcoded values)
            date_str = pd.Timestamp(selected_date).strftime("%Y-%m-%d")
            # Convert to minutes from midnight
            open_minutes = open_time * 60
            close_minutes = close_time * 60
            
            # Draw opening time line
            ax.axvline(x=open_minutes, color='green', linestyle='--', linewidth=2, alpha=0.7, label='Opening time')
            ax.text(open_minutes, ax.get_ylim()[1] * 0.85, f'Open\n{int(open_time):02d}:00', 
                   rotation=0, va='top', ha='center', fontsize=10, color='green', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='green', alpha=0.8))
            
            # Draw closing time line
            ax.axvline(x=close_minutes, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Closing time')
            ax.text(close_minutes, ax.get_ylim()[1] * 0.85, f'Close\n{int(close_time):02d}:00', 
                   rotation=0, va='top', ha='center', fontsize=10, color='red', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='red', alpha=0.8))
            
            # Formatting
            ax.set_title(f'{date_str} - Real Data vs Chained GAN Prediction (Opening→Closing)', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Time (minutes from midnight)', fontsize=12)
            ax.set_ylabel('People count', fontsize=12)
            ax.set_xlim(0, minutes_per_day)
            ax.set_ylim(0, max(210, day_data.max() + 10))
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right')
            
            # Add hour markers
            for hour in range(0, 25, 3):
                ax.axvline(x=hour * 60, color='gray', linestyle=':', alpha=0.3)
                ax.text(hour * 60, ax.get_ylim()[1] * 0.95, f'{hour:02d}:00', 
                       rotation=90, va='top', ha='right', fontsize=9, alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Results saved to '{save_path}'")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def load_generator_and_predict(db_path=None, target_date=None, 
                                n_hourly_avgs=None, n_recent_minutes=None, seq_length=None,
                                noise_dim=None, model_path=None, num_samples=None):
    """Load a trained generator and create predictions until gym closes
    
    This function chains multiple predictions to extend from the current time
    until the gym closing time for that day.
    
    Args:
        db_path: Path to database (defaults to Config.DB_PATH)
        target_date: Date string 'YYYY-MM-DD' or datetime object. If None, uses most recent data
        n_hourly_avgs: Number of hourly averages in context (defaults to Config.N_HOURLY_AVGS)
        n_recent_minutes: Number of recent minutes in context (defaults to Config.N_RECENT_MINUTES)
        seq_length: Number of future minutes to predict per iteration (defaults to Config.SEQ_LENGTH)
        noise_dim: Noise dimension (defaults to Config.NOISE_DIM)
        model_path: Path to saved generator model (defaults to Config.MODEL_PATH)
        num_samples: Number of samples to generate and average (defaults to Config.NUM_SAMPLES)
    
    Returns:
        Dictionary with:
            - 'timestamps': List of timestamp strings for predictions (until gym closes)
            - 'predictions': List of predicted people counts (until gym closes)
            - 'context_end': Timestamp where prediction starts
    """
    # Apply defaults from Config
    if db_path is None: db_path = Config.DB_PATH
    if n_hourly_avgs is None: n_hourly_avgs = Config.N_HOURLY_AVGS
    if n_recent_minutes is None: n_recent_minutes = Config.N_RECENT_MINUTES
    if seq_length is None: seq_length = Config.SEQ_LENGTH
    if noise_dim is None: noise_dim = Config.NOISE_DIM
    if model_path is None: model_path = Config.MODEL_PATH
    if num_samples is None: num_samples = Config.NUM_SAMPLES
    
    # Load data
    data, data_min, data_max, timestamps, valid_mask = load_db_data(db_path)
    
    # Convert target date if provided
    if target_date is not None:
        if isinstance(target_date, str):
            target_date = pd.Timestamp(target_date)
        elif hasattr(target_date, 'date'):
            # If it's a datetime object, convert to Timestamp
            target_date = pd.Timestamp(target_date)
        else:
            # If it's a date object, convert to Timestamp
            target_date = pd.Timestamp(target_date)
        target_date = target_date.normalize()
    else:
        # Use most recent day
        target_date = timestamps[-1].normalize()
    
    # Determine gym opening time for this day using Config
    dow = target_date.dayofweek
    open_time, close_time = Config.get_opening_hours(dow)
    opening_hour = int(open_time)
    
    # Check if we have data for this specific day
    day_mask = timestamps.normalize() == target_date
    day_indices = np.where(day_mask)[0]
    
    min_start = n_hourly_avgs * 60 + n_recent_minutes
    
    if len(day_indices) > 0:
        # Day has data - start prediction from gym opening time for comparison
        # Find the opening time for this day
        opening_time = target_date + pd.Timedelta(hours=opening_hour)
        
        # Find the closest timestamp to opening time (should have enough history)
        opening_mask = timestamps >= opening_time
        opening_indices = np.where(opening_mask)[0]
        
        if len(opening_indices) > 0 and opening_indices[0] >= min_start:
            # Use opening time as prediction start
            pred_idx = opening_indices[0]
        else:
            # Fall back to first available point with enough history
            pred_idx = max(day_indices[0], min_start)
    else:
        # No data for this day - use the latest available data point before target date
        day_mask = timestamps.normalize() <= target_date
        valid_indices = np.where(day_mask)[0]
        
        if len(valid_indices) == 0:
            raise ValueError(f"No data available for {target_date}")
        
        pred_idx = valid_indices[-1]
    
    # Check if we have enough history
    if pred_idx < min_start:
        raise ValueError(f"Not enough historical data. Need {min_start} minutes of history")
    
    # Extract context
    hourly_avgs = []
    for h in range(n_hourly_avgs, 0, -1):
        hour_start = pred_idx - h * 60
        hour_end = pred_idx - (h - 1) * 60
        hourly_avg = np.mean(data[hour_start:hour_end])
        hourly_avgs.append(hourly_avg)
    
    recent_minutes = data[pred_idx - n_recent_minutes:pred_idx]
    context = np.concatenate([hourly_avgs, recent_minutes])
    
    # Extract time features
    timestamp = timestamps[pred_idx]
    hour_of_day = timestamp.hour / 23.0
    dow = timestamp.dayofweek
    is_weekday = 1.0 if dow < 5 else 0.0
    is_weekend = 1.0 if dow >= 5 else 0.0
    sin_dow = np.sin(2 * np.pi * dow / 7)
    cos_dow = np.cos(2 * np.pi * dow / 7)
    day_of_year = timestamp.dayofyear / 365.0
    
    # Get opening hours from Config (RWTH Gym schedule)
    open_time, close_time = Config.get_opening_hours(dow)
    
    # Calculate minutes until gym closes
    close_time_minutes = int(close_time * 60)
    current_time_minutes = timestamp.hour * 60 + timestamp.minute
    minutes_until_close = close_time_minutes - current_time_minutes
    
    # If gym is already closed or about to close, return empty predictions
    if minutes_until_close <= 0:
        return {
            'timestamps': [],
            'predictions': [],
            'context_end': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'message': 'Gym is closed'
        }
    
    # Load generator model
    context_length = n_hourly_avgs + n_recent_minutes
    generator = Generator(noise_dim, context_length, seq_length, time_features_dim=8).to(device)
    generator.load_state_dict(torch.load(model_path, map_location=device))
    generator.eval()
    
    # Store all predictions and timestamps
    all_predictions = []
    all_timestamps = []
    
    # Working variables for chaining predictions
    current_timestamp = timestamp
    current_context = context.copy()
    
    # Chain predictions until gym closes
    with torch.no_grad():
        while True:
            # Calculate time until closing for current prediction point
            current_time_in_hours = current_timestamp.hour + current_timestamp.minute / 60.0
            current_dow = current_timestamp.dayofweek
            
            # Get closing time from Config
            _, current_close_time = Config.get_opening_hours(current_dow)
            
            minutes_left = int((current_close_time - current_time_in_hours) * 60)
            
            # Stop if we've reached closing time
            if minutes_left <= 0:
                break
            
            # Determine how many minutes to predict (up to seq_length or until close)
            predict_length = min(seq_length, minutes_left)
            
            # Calculate time features for this prediction
            hour_of_day = current_timestamp.hour / 23.0
            is_weekday = 1.0 if current_dow < 5 else 0.0
            is_weekend = 1.0 if current_dow >= 5 else 0.0
            sin_dow = np.sin(2 * np.pi * current_dow / 7)
            cos_dow = np.cos(2 * np.pi * current_dow / 7)
            day_of_year = current_timestamp.dayofyear / 365.0
            time_until_open = (open_time - current_time_in_hours) / 24.0 if current_time_in_hours < open_time else -1.0
            time_until_close = (current_close_time - current_time_in_hours) / 24.0 if current_time_in_hours < current_close_time else -1.0
            
            time_feat = np.array([[
                hour_of_day, is_weekday, is_weekend, sin_dow, cos_dow,
                day_of_year, time_until_open, time_until_close
            ]], dtype=np.float32)
            
            # Generate predictions (average multiple samples)
            batch_predictions = []
            context_tensor = torch.tensor(current_context, dtype=torch.float32, device=device).unsqueeze(0)
            time_feat_tensor = torch.tensor(time_feat, dtype=torch.float32, device=device)
            
            for _ in range(num_samples):
                noise = torch.randn(1, noise_dim, dtype=torch.float32, device=device)
                prediction = generator(noise, context_tensor, time_feat_tensor).cpu().numpy()[0]
                batch_predictions.append(prediction)
            
            # Average predictions
            avg_prediction = np.mean(batch_predictions, axis=0)
            
            # Only use the predictions we need (up to closing time)
            avg_prediction = avg_prediction[:predict_length]
            
            # Denormalize
            prediction_denorm = (avg_prediction + 1) / 2 * (data_max - data_min) + data_min
            prediction_denorm = np.clip(prediction_denorm, 0, 200)
            
            # Create timestamps for this batch of predictions
            batch_timestamps = pd.date_range(
                start=current_timestamp + pd.Timedelta(minutes=1),
                periods=predict_length,
                freq='1min'
            )
            
            # Store predictions
            all_predictions.extend(prediction_denorm.tolist())
            all_timestamps.extend(batch_timestamps)
            
            # If we've reached closing time or predicted everything we need, stop
            if predict_length < seq_length or len(all_predictions) >= minutes_until_close:
                break
            
            # Update context for next iteration by using the predictions we just made
            # Normalize the predictions back for use as context
            normalized_predictions = 2 * (prediction_denorm - data_min) / (data_max - data_min) - 1
            
            # Update recent minutes context: shift and add new predictions
            # We'll use the predicted values as if they were real data
            context_update_length = min(len(normalized_predictions), n_recent_minutes)
            new_recent = np.concatenate([
                current_context[n_hourly_avgs + context_update_length:],
                normalized_predictions[-context_update_length:]
            ])
            
            # For hourly averages, we keep them mostly the same but might update the most recent one
            # if we've predicted a full hour
            new_hourly = current_context[:n_hourly_avgs].copy()
            if len(normalized_predictions) >= 60:
                # Update the most recent hourly average
                new_hourly[-1] = np.mean(normalized_predictions[-60:])
            
            current_context = np.concatenate([new_hourly, new_recent])
            
            # Update current timestamp to the end of our prediction
            current_timestamp = batch_timestamps[-1]
    
    return {
        'timestamps': [ts.strftime('%Y-%m-%d %H:%M:%S') for ts in all_timestamps],
        'predictions': all_predictions,
        'context_end': timestamp.strftime('%Y-%m-%d %H:%M:%S')
    }


if __name__ == "__main__":
    print("Training GAN for time series prediction...")
    
    # Print configuration
    Config.print_config()
    
    # Load data from SQLite database
    data, data_min, data_max, timestamps, valid_mask = load_db_data(Config.DB_PATH)
    
    # Check if resuming from checkpoint
    import os
    generator_checkpoint = None
    discriminator_checkpoint = None
    
    if Config.RESUME_FROM is not None:
        print(f"\nAttempting to resume from run: {Config.RESUME_FROM}")
        gen_checkpoint_path = os.path.join(Config.MODEL_DIR, f'{Config.RESUME_FROM}_generator_latest.pth')
        disc_checkpoint_path = os.path.join(Config.MODEL_DIR, f'{Config.RESUME_FROM}_discriminator_latest.pth')
        
        if os.path.exists(gen_checkpoint_path) and os.path.exists(disc_checkpoint_path):
            generator_checkpoint = gen_checkpoint_path
            discriminator_checkpoint = disc_checkpoint_path
            print(f"Found checkpoints:")
            print(f"  Generator: {gen_checkpoint_path}")
            print(f"  Discriminator: {disc_checkpoint_path}")
        else:
            print(f"Warning: Checkpoint not found at {gen_checkpoint_path}")
            print("Starting new training run instead...")
    
    # Train the GAN
    generator, discriminator, opening_hours_lookup = train_gan(
        data,
        timestamps,
        valid_mask,
        n_epochs=Config.N_EPOCHS,
        batch_size=Config.BATCH_SIZE,
        n_hourly_avgs=Config.N_HOURLY_AVGS,
        n_recent_minutes=Config.N_RECENT_MINUTES,
        seq_length=Config.SEQ_LENGTH,
        noise_dim=Config.NOISE_DIM,
        daytime_only=Config.DAYTIME_ONLY,
        data_min=data_min,
        data_max=data_max,
        save_interval=Config.SAVE_INTERVAL,
        run_name=Config.RUN_NAME,
        model_dir=Config.MODEL_DIR,
        generator_checkpoint=generator_checkpoint,
        discriminator_checkpoint=discriminator_checkpoint
    )
    
    # Final visualization
    print("\nGenerating final visualization...")
    visualize_results(generator, data, timestamps, data_min, data_max,
                     n_hourly_avgs=Config.N_HOURLY_AVGS,
                     n_recent_minutes=Config.N_RECENT_MINUTES,
                     seq_length=Config.SEQ_LENGTH, 
                     noise_dim=Config.NOISE_DIM,
                     opening_hours_lookup=opening_hours_lookup,
                     save_path=f'gan_{Config.RUN_NAME}_final_predictions.png')
    
    # Save final models
    import os
    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    final_gen_path = os.path.join(Config.MODEL_DIR, 'generator_final.pth')
    final_disc_path = os.path.join(Config.MODEL_DIR, 'discriminator_final.pth')
    torch.save(generator.state_dict(), final_gen_path)
    torch.save(discriminator.state_dict(), final_disc_path)
    print(f"Final models saved to '{final_gen_path}' and '{final_disc_path}'")
