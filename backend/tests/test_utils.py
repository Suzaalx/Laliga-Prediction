import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from app.utils.validation import (
    MatchDataValidator,
    TeamValidator,
    validate_match_data,
    validate_team_name,
    validate_csv_data,
    validate_prediction_request
)
from app.utils.helpers import (
    fuzzy_match_team,
    clean_team_name,
    calculate_form_points,
    get_rolling_average,
    calculate_elo_rating,
    calculate_poisson_probability,
    calculate_match_importance,
    normalize_features,
    calculate_team_strength,
    calculate_head_to_head_stats,
    safe_divide,
    clamp,
    exponential_decay_weights,
    linear_decay_weights
)

class TestValidation:
    """Test validation utilities"""
    
    def test_match_data_validator(self):
        """Test MatchDataValidator"""
        # Valid data
        valid_data = {
            'date': datetime(2023, 8, 15),
            'home_team': 'Real Madrid',
            'away_team': 'Barcelona',
            'home_goals': 2,
            'away_goals': 1,
            'home_shots': 15,
            'away_shots': 8
        }
        
        validator = MatchDataValidator(**valid_data)
        assert validator.home_team == 'Real Madrid'
        assert validator.away_team == 'Barcelona'
        assert validator.home_goals == 2
        
        # Invalid data - negative goals
        with pytest.raises(ValueError):
            MatchDataValidator(
                date=datetime(2023, 8, 15),
                home_team='Real Madrid',
                away_team='Barcelona',
                home_goals=-1,
                away_goals=1
            )
        
        # Invalid data - same teams
        with pytest.raises(ValueError):
            MatchDataValidator(
                date=datetime(2023, 8, 15),
                home_team='Real Madrid',
                away_team='Real Madrid',
                home_goals=2,
                away_goals=1
            )
    
    def test_team_validator(self):
        """Test TeamValidator"""
        # Valid data
        valid_data = {
            'name': 'Real Madrid',
            'short_name': 'RMA',
            'country': 'Spain'
        }
        
        validator = TeamValidator(**valid_data)
        assert validator.name == 'Real Madrid'
        assert validator.short_name == 'RMA'
        
        # Invalid data - empty name
        with pytest.raises(ValueError):
            TeamValidator(
                name='',
                short_name='RMA',
                country='Spain'
            )
    
    def test_validate_match_data(self):
        """Test match data validation function"""
        # Valid data
        valid_data = {
            'Date': '15/08/2023',
            'HomeTeam': 'Real Madrid',
            'AwayTeam': 'Barcelona',
            'FTHG': '2',
            'FTAG': '1',
            'FTR': 'H'
        }
        
        result = validate_match_data(valid_data)
        assert result['is_valid'] is True
        assert len(result['errors']) == 0
        
        # Invalid data - missing required field
        invalid_data = {
            'Date': '15/08/2023',
            'HomeTeam': 'Real Madrid',
            # Missing AwayTeam
            'FTHG': '2',
            'FTAG': '1'
        }
        
        result = validate_match_data(invalid_data)
        assert result['is_valid'] is False
        assert len(result['errors']) > 0
    
    def test_validate_team_name(self):
        """Test team name validation"""
        # Valid team names
        assert validate_team_name('Real Madrid') is True
        assert validate_team_name('FC Barcelona') is True
        assert validate_team_name('Athletic Bilbao') is True
        
        # Invalid team names
        assert validate_team_name('') is False
        assert validate_team_name('   ') is False
        assert validate_team_name('A') is False  # Too short
        assert validate_team_name('A' * 101) is False  # Too long
    
    def test_validate_csv_data(self):
        """Test CSV data validation"""
        # Valid CSV data
        valid_csv = pd.DataFrame([
            {
                'Date': '15/08/2023',
                'HomeTeam': 'Real Madrid',
                'AwayTeam': 'Barcelona',
                'FTHG': 2,
                'FTAG': 1,
                'FTR': 'H'
            },
            {
                'Date': '22/08/2023',
                'HomeTeam': 'Barcelona',
                'AwayTeam': 'Real Madrid',
                'FTHG': 1,
                'FTAG': 3,
                'FTR': 'A'
            }
        ])
        
        result = validate_csv_data(valid_csv)
        assert result['is_valid'] is True
        assert result['total_rows'] == 2
        assert result['valid_rows'] == 2
        assert len(result['errors']) == 0
        
        # Invalid CSV data - missing columns
        invalid_csv = pd.DataFrame([
            {
                'Date': '15/08/2023',
                'HomeTeam': 'Real Madrid',
                # Missing required columns
            }
        ])
        
        result = validate_csv_data(invalid_csv)
        assert result['is_valid'] is False
        assert len(result['errors']) > 0
    
    def test_validate_prediction_request(self):
        """Test prediction request validation"""
        # Valid request
        valid_request = {
            'home_team': 'Real Madrid',
            'away_team': 'Barcelona',
            'match_date': '2023-09-15T20:00:00'
        }
        
        result = validate_prediction_request(valid_request)
        assert result['is_valid'] is True
        assert len(result['errors']) == 0
        
        # Invalid request - same teams
        invalid_request = {
            'home_team': 'Real Madrid',
            'away_team': 'Real Madrid',
            'match_date': '2023-09-15T20:00:00'
        }
        
        result = validate_prediction_request(invalid_request)
        assert result['is_valid'] is False
        assert len(result['errors']) > 0
        
        # Invalid request - past date
        past_request = {
            'home_team': 'Real Madrid',
            'away_team': 'Barcelona',
            'match_date': '2020-01-01T20:00:00'
        }
        
        result = validate_prediction_request(past_request)
        assert result['is_valid'] is False
        assert any('past' in error.lower() for error in result['errors'])

class TestHelpers:
    """Test helper utilities"""
    
    def test_clean_team_name(self):
        """Test team name cleaning"""
        test_cases = [
            ('Real Madrid', 'Real Madrid'),
            ('real madrid', 'Real Madrid'),
            ('REAL MADRID', 'Real Madrid'),
            ('Real  Madrid', 'Real Madrid'),  # Extra spaces
            ('  Real Madrid  ', 'Real Madrid'),  # Leading/trailing spaces
            ('Real Madrid CF', 'Real Madrid'),  # Remove CF suffix
            ('FC Barcelona', 'Barcelona'),  # Remove FC prefix
            ('Club Atlético de Madrid', 'Atlético de Madrid'),  # Remove Club prefix
        ]
        
        for input_name, expected in test_cases:
            result = clean_team_name(input_name)
            assert result == expected
    
    def test_fuzzy_match_team(self):
        """Test fuzzy team matching"""
        team_names = ['Real Madrid', 'FC Barcelona', 'Atlético Madrid', 'Athletic Bilbao']
        
        # Exact match
        result = fuzzy_match_team('Real Madrid', team_names)
        assert result == 'Real Madrid'
        
        # Fuzzy match
        result = fuzzy_match_team('Real', team_names)
        assert result == 'Real Madrid'
        
        result = fuzzy_match_team('Barca', team_names)
        assert result == 'FC Barcelona'
        
        result = fuzzy_match_team('Atletico', team_names)  # Missing accent
        assert result == 'Atlético Madrid'
        
        # No match
        result = fuzzy_match_team('NonExistentTeam', team_names)
        assert result is None
        
        # Low threshold
        result = fuzzy_match_team('Real', team_names, threshold=0.9)
        assert result is None  # 'Real' vs 'Real Madrid' might not meet high threshold
    
    def test_calculate_form_points(self):
        """Test form points calculation"""
        # All wins
        results = ['W', 'W', 'W', 'W', 'W']
        form_points = calculate_form_points(results)
        assert form_points == 3.0
        
        # All draws
        results = ['D', 'D', 'D', 'D', 'D']
        form_points = calculate_form_points(results)
        assert form_points == 1.0
        
        # All losses
        results = ['L', 'L', 'L', 'L', 'L']
        form_points = calculate_form_points(results)
        assert form_points == 0.0
        
        # Mixed results
        results = ['W', 'D', 'L', 'W', 'D']
        form_points = calculate_form_points(results)
        assert 0 < form_points < 3
        
        # With weights (recent matches more important)
        results = ['L', 'L', 'L', 'W', 'W']  # Recent wins
        form_points_weighted = calculate_form_points(results, weights=[0.1, 0.1, 0.2, 0.3, 0.3])
        form_points_unweighted = calculate_form_points(results)
        assert form_points_weighted > form_points_unweighted
    
    def test_get_rolling_average(self):
        """Test rolling average calculation"""
        values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        
        # Simple rolling average
        avg = get_rolling_average(values, window=3)
        assert avg == 8.0  # Average of [8, 9, 10]
        
        # Rolling average with weights
        weights = [0.1, 0.3, 0.6]
        avg_weighted = get_rolling_average(values, window=3, weights=weights)
        expected = 0.1 * 8 + 0.3 * 9 + 0.6 * 10
        assert abs(avg_weighted - expected) < 0.001
        
        # Window larger than data
        avg = get_rolling_average([1, 2], window=5)
        assert avg == 1.5  # Average of all available data
        
        # Empty data
        avg = get_rolling_average([], window=3)
        assert avg == 0.0
    
    def test_calculate_elo_rating(self):
        """Test Elo rating calculation"""
        # Team wins (expected)
        new_rating = calculate_elo_rating(
            current_rating=1500,
            opponent_rating=1400,
            actual_score=1.0,  # Win
            k_factor=32
        )
        assert new_rating > 1500  # Rating should increase
        
        # Team loses (unexpected)
        new_rating = calculate_elo_rating(
            current_rating=1500,
            opponent_rating=1400,
            actual_score=0.0,  # Loss
            k_factor=32
        )
        assert new_rating < 1500  # Rating should decrease significantly
        
        # Draw
        new_rating = calculate_elo_rating(
            current_rating=1500,
            opponent_rating=1500,
            actual_score=0.5,  # Draw
            k_factor=32
        )
        assert new_rating == 1500  # Rating should stay the same
    
    def test_calculate_poisson_probability(self):
        """Test Poisson probability calculation"""
        # P(X = 2) with lambda = 1.5
        prob = calculate_poisson_probability(2, 1.5)
        expected = (1.5**2 * np.exp(-1.5)) / np.math.factorial(2)
        assert abs(prob - expected) < 0.001
        
        # P(X = 0) with lambda = 2.0
        prob = calculate_poisson_probability(0, 2.0)
        expected = np.exp(-2.0)
        assert abs(prob - expected) < 0.001
        
        # Edge case: lambda = 0
        prob = calculate_poisson_probability(0, 0.0)
        assert prob == 1.0
        
        prob = calculate_poisson_probability(1, 0.0)
        assert prob == 0.0
    
    def test_calculate_match_importance(self):
        """Test match importance calculation"""
        season_start = datetime(2023, 8, 1)
        season_end = datetime(2024, 5, 31)
        
        # Early season match
        early_match = datetime(2023, 8, 15)
        importance = calculate_match_importance(early_match, season_start, season_end)
        assert 0 <= importance <= 1
        
        # Mid-season match
        mid_match = datetime(2024, 1, 15)
        importance_mid = calculate_match_importance(mid_match, season_start, season_end)
        
        # Late season match
        late_match = datetime(2024, 5, 15)
        importance_late = calculate_match_importance(late_match, season_start, season_end)
        
        # Late season matches should be more important
        assert importance_late > importance_mid > importance
    
    def test_normalize_features(self):
        """Test feature normalization"""
        features = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        
        # Z-score normalization
        normalized = normalize_features(features, method='zscore')
        assert normalized.shape == features.shape
        # Check that each column has mean ≈ 0 and std ≈ 1
        assert abs(np.mean(normalized[:, 0])) < 0.001
        assert abs(np.std(normalized[:, 0]) - 1.0) < 0.001
        
        # Min-max normalization
        normalized = normalize_features(features, method='minmax')
        assert normalized.shape == features.shape
        # Check that values are between 0 and 1
        assert np.all(normalized >= 0)
        assert np.all(normalized <= 1)
        # Check that min is 0 and max is 1 for each column
        assert np.all(np.min(normalized, axis=0) == 0)
        assert np.all(np.max(normalized, axis=0) == 1)
    
    def test_calculate_team_strength(self):
        """Test team strength calculation"""
        matches = pd.DataFrame([
            {
                'date': datetime(2023, 8, 15),
                'goals_scored': 2,
                'goals_conceded': 1,
                'venue': 'home'
            },
            {
                'date': datetime(2023, 8, 22),
                'goals_scored': 1,
                'goals_conceded': 2,
                'venue': 'away'
            }
        ])
        
        strength = calculate_team_strength(
            matches,
            reference_date=datetime(2023, 9, 1),
            decay_factor=0.01
        )
        
        assert 'attack_strength' in strength
        assert 'defense_strength' in strength
        assert 'home_advantage' in strength
        
        assert strength['attack_strength'] > 0
        assert strength['defense_strength'] > 0
    
    def test_calculate_head_to_head_stats(self):
        """Test head-to-head statistics calculation"""
        matches = pd.DataFrame([
            {
                'date': datetime(2023, 8, 15),
                'team1_goals': 2,
                'team2_goals': 1,
                'result': 'team1_win'
            },
            {
                'date': datetime(2023, 8, 22),
                'team1_goals': 1,
                'team2_goals': 1,
                'result': 'draw'
            },
            {
                'date': datetime(2023, 8, 29),
                'team1_goals': 0,
                'team2_goals': 2,
                'result': 'team2_win'
            }
        ])
        
        stats = calculate_head_to_head_stats(matches)
        
        assert 'total_matches' in stats
        assert 'team1_wins' in stats
        assert 'team2_wins' in stats
        assert 'draws' in stats
        assert 'team1_goals_avg' in stats
        assert 'team2_goals_avg' in stats
        
        assert stats['total_matches'] == 3
        assert stats['team1_wins'] == 1
        assert stats['team2_wins'] == 1
        assert stats['draws'] == 1
        assert stats['team1_goals_avg'] == 1.0  # (2+1+0)/3
        assert stats['team2_goals_avg'] == 4.0/3  # (1+1+2)/3
    
    def test_safe_divide(self):
        """Test safe division"""
        # Normal division
        assert safe_divide(10, 2) == 5.0
        assert safe_divide(7, 3) == 7/3
        
        # Division by zero
        assert safe_divide(10, 0) == 0.0
        assert safe_divide(10, 0, default=1.0) == 1.0
        
        # Zero divided by number
        assert safe_divide(0, 5) == 0.0
    
    def test_clamp(self):
        """Test value clamping"""
        # Value within range
        assert clamp(5, 0, 10) == 5
        assert clamp(0, 0, 10) == 0
        assert clamp(10, 0, 10) == 10
        
        # Value below range
        assert clamp(-5, 0, 10) == 0
        
        # Value above range
        assert clamp(15, 0, 10) == 10
        
        # Float values
        assert clamp(5.5, 0.0, 10.0) == 5.5
        assert clamp(-1.5, 0.0, 10.0) == 0.0
        assert clamp(12.5, 0.0, 10.0) == 10.0
    
    def test_exponential_decay_weights(self):
        """Test exponential decay weights"""
        weights = exponential_decay_weights(5, decay_factor=0.1)
        
        assert len(weights) == 5
        assert all(w > 0 for w in weights)
        assert weights[0] < weights[-1]  # Recent values have higher weights
        
        # Check that weights sum to 1
        assert abs(sum(weights) - 1.0) < 0.001
        
        # Check exponential decay property
        for i in range(len(weights) - 1):
            ratio = weights[i+1] / weights[i]
            assert abs(ratio - np.exp(0.1)) < 0.001
    
    def test_linear_decay_weights(self):
        """Test linear decay weights"""
        weights = linear_decay_weights(5)
        
        assert len(weights) == 5
        assert all(w > 0 for w in weights)
        assert weights[0] < weights[-1]  # Recent values have higher weights
        
        # Check that weights sum to 1
        assert abs(sum(weights) - 1.0) < 0.001
        
        # Check linear decay property
        differences = [weights[i+1] - weights[i] for i in range(len(weights) - 1)]
        # All differences should be approximately equal
        for i in range(len(differences) - 1):
            assert abs(differences[i] - differences[i+1]) < 0.001