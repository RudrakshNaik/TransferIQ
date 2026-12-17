-- TransferIQ Phase 3B: initial schema (MySQL 8.0.16+ / 8.4 LTS).
-- Run as a database administrator. Creates objects only; no DROP or DELETE.
-- Source CSVs and trained models are not modified. Population is a separate step.
CREATE DATABASE IF NOT EXISTS transferiq
    CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE transferiq;

-- Stable Transfermarkt identifiers; names are archived, not a live profile.
CREATE TABLE IF NOT EXISTS players (
    player_id BIGINT UNSIGNED NOT NULL,
    name VARCHAR(255) NOT NULL,
    PRIMARY KEY (player_id),
    INDEX ix_players_name (name)
) ENGINE=InnoDB;

-- Use source club IDs, never an invented ID or the player's current club.
CREATE TABLE IF NOT EXISTS clubs (
    club_id BIGINT UNSIGNED NOT NULL,
    club_name VARCHAR(255) NOT NULL,
    PRIMARY KEY (club_id),
    INDEX ix_clubs_name (club_name)
) ENGINE=InnoDB;

-- One published historical value per player and valuation date.
-- Position, foot and height are archived profile fields, not independently dated.
CREATE TABLE IF NOT EXISTS valuation_snapshots (
    player_id BIGINT UNSIGNED NOT NULL,
    valuation_date DATE NOT NULL,
    club_id BIGINT UNSIGNED NOT NULL,
    position VARCHAR(50) NOT NULL,
    foot VARCHAR(30) NULL,
    height_in_cm DOUBLE NULL,
    age DOUBLE NOT NULL,
    season_start SMALLINT UNSIGNED NOT NULL,
    market_value_in_eur BIGINT UNSIGNED NOT NULL,
    dataset_split ENUM('train','validation','test') NOT NULL,
    PRIMARY KEY (player_id, valuation_date),
    INDEX ix_valuation_date (valuation_date),
    INDEX ix_valuation_club_date (club_id, valuation_date),
    INDEX ix_valuation_position_date (position, valuation_date),
    CONSTRAINT fk_valuation_player FOREIGN KEY (player_id) REFERENCES players(player_id),
    CONSTRAINT fk_valuation_club FOREIGN KEY (club_id) REFERENCES clubs(club_id),
    CONSTRAINT ck_valuation_positive CHECK (market_value_in_eur > 0),
    CONSTRAINT ck_valuation_age CHECK (age >= 0),
    CONSTRAINT ck_valuation_height CHECK (height_in_cm IS NULL OR height_in_cm > 0)
) ENGINE=InnoDB;

-- Annual EPL features as computed in the existing preprocessing pipeline.
-- Rates remain NULL when undefined; the raw observed zero is not a missing value.
CREATE TABLE IF NOT EXISTS performance_365d (
    player_id BIGINT UNSIGNED NOT NULL,
    valuation_date DATE NOT NULL,
    appearances_365d INT UNSIGNED NOT NULL,
    minutes_played_365d INT UNSIGNED NOT NULL,
    goals_365d INT UNSIGNED NOT NULL,
    assists_365d INT UNSIGNED NOT NULL,
    yellow_cards_365d INT UNSIGNED NOT NULL,
    red_cards_365d INT UNSIGNED NOT NULL,
    goals_per90 DOUBLE NULL,
    assists_per90 DOUBLE NULL,
    yellow_cards_per90 DOUBLE NULL,
    red_cards_per90 DOUBLE NULL,
    PRIMARY KEY (player_id, valuation_date),
    CONSTRAINT fk_performance_snapshot FOREIGN KEY (player_id, valuation_date)
        REFERENCES valuation_snapshots(player_id, valuation_date)
) ENGINE=InnoDB;

-- Frozen V2 retrospective archive: one row per evaluated snapshot.
-- This is NOT a live predictions table. Currency is EUR (not EUR millions).
-- Floating-point model estimates retain the original numerical precision.
CREATE TABLE IF NOT EXISTS retrospective_predictions (
    player_id BIGINT UNSIGNED NOT NULL,
    valuation_date DATE NOT NULL,
    prior_date DATE NULL,
    advanced_available TINYINT UNSIGNED NOT NULL,
    route ENUM('advanced_history','basic_history','v1_performance_only') NOT NULL,
    prior_prediction_eur DOUBLE NULL,
    v1_prediction_eur DOUBLE NOT NULL,
    basic_V2C_90d_eur DOUBLE NULL,
    advanced_V2C_90d_eur DOUBLE NULL,
    hybrid_V2C_90d_eur DOUBLE NOT NULL,
    basic_HGB_absolute_loss_eur DOUBLE NULL,
    advanced_HGB_absolute_loss_eur DOUBLE NULL,
    hybrid_HGB_absolute_loss_eur DOUBLE NOT NULL,
    PRIMARY KEY (player_id, valuation_date),
    INDEX ix_predictions_date_route (valuation_date, route),
    CONSTRAINT fk_prediction_snapshot FOREIGN KEY (player_id, valuation_date)
        REFERENCES valuation_snapshots(player_id, valuation_date),
    CONSTRAINT ck_prediction_flag CHECK (advanced_available IN (0,1)),
    CONSTRAINT ck_prediction_prior CHECK (
        (prior_date IS NULL AND prior_prediction_eur IS NULL)
        OR (prior_date IS NOT NULL AND prior_date < valuation_date
            AND prior_prediction_eur IS NOT NULL AND prior_prediction_eur > 0)
    ),
    CONSTRAINT ck_prediction_values CHECK (
        v1_prediction_eur >= 0 AND hybrid_V2C_90d_eur >= 0
        AND hybrid_HGB_absolute_loss_eur >= 0
        AND (basic_V2C_90d_eur IS NULL OR basic_V2C_90d_eur >= 0)
        AND (advanced_V2C_90d_eur IS NULL OR advanced_V2C_90d_eur >= 0)
        AND (basic_HGB_absolute_loss_eur IS NULL OR basic_HGB_absolute_loss_eur >= 0)
        AND (advanced_HGB_absolute_loss_eur IS NULL OR advanced_HGB_absolute_loss_eur >= 0)
    ),
    CONSTRAINT ck_prediction_route CHECK (
        (route = 'v1_performance_only' AND prior_date IS NULL
            AND basic_V2C_90d_eur IS NULL AND advanced_V2C_90d_eur IS NULL
            AND basic_HGB_absolute_loss_eur IS NULL AND advanced_HGB_absolute_loss_eur IS NULL)
        OR (route = 'basic_history' AND prior_date IS NOT NULL AND advanced_available = 0
            AND basic_V2C_90d_eur IS NOT NULL AND advanced_V2C_90d_eur IS NULL
            AND basic_HGB_absolute_loss_eur IS NOT NULL AND advanced_HGB_absolute_loss_eur IS NULL)
        OR (route = 'advanced_history' AND prior_date IS NOT NULL AND advanced_available = 1
            AND basic_V2C_90d_eur IS NOT NULL AND advanced_V2C_90d_eur IS NOT NULL
            AND basic_HGB_absolute_loss_eur IS NOT NULL AND advanced_HGB_absolute_loss_eur IS NOT NULL)
    )
) ENGINE=InnoDB;

SHOW TABLES;
