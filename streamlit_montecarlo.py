"""
# CO2 Storage Monte Carlo Simulation Dashboard

#This Streamlit app performs Monte Carlo simulations for CO2 storage capacity calculations using three different methodologies:

## Formula 1: MCO2 = VPV × (1 − Swiir) × B × ρCO2 × E
## Formula 2: MCO2 = VPV × ρCO2 × E  
## Formula 3: MCO2 = A × h × NTG × φ × ρCO2 × E

#Where:
- MCO2 = CO2 mass storage capacity
- VPV = Pore volume
- Swiir = Irreducible water saturation
- B = Formation volume factor
- ρCO2 = CO2 density
- E = Storage efficiency factor
- A = Area
- h = Thickness
- NTG = Net-to-gross ratio
- φ = Porosity
"""
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(40)

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")

# Page configuration
st.set_page_config(
    page_title="CO2 Storage Monte Carlo Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .formula-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #1f77b4;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def calculate_triangular_stats(min_val, max_val, most_likely):
    """Calculate mean and standard deviation for triangular distribution."""
    mean = (min_val + max_val + most_likely) / 3
    variance = (min_val**2 + max_val**2 + most_likely**2 - min_val*max_val - min_val*most_likely - max_val*most_likely) / 18
    std = np.sqrt(variance)
    return mean, std

def sample_pert(a, m, b, size=10_000, lam=4.0, rng=None):
    """
    Beta-PERT sampler. Assumes a <= m <= b and a < b.
    lam controls concentration around m (default 4).
    """
    if rng is None:
        rng = np.random.default_rng(40)  # Use consistent random state if none provided
    
    # Handle the degenerate cases where m == a or m == b safely
    if m == a and m == b:
        return np.full(size, a)

    # Compute alpha, beta
    width = b - a
    alpha = 1.0 + lam * (m - a) / width
    beta = 1.0 + lam * (b - m) / width

    # Numerical guard: ensure > 0
    alpha = max(alpha, 1e-12)
    beta  = max(beta, 1e-12)

    y = rng.beta(alpha, beta, size=size)
    return a + y * width

def generate_samples(parameters, n_samples=10000):
    """Generate random samples for all parameters based on their distributions."""
    samples = {}
    
    # Create a random number generator with fixed seed for reproducibility
    rng = np.random.default_rng(40)
    
    for param_name, param_props in parameters.items():
        if param_props['distribution'] == 'normal':
            raw_samples = rng.normal(param_props['mean'], param_props['std'], n_samples)
            samples[param_name] = np.clip(raw_samples, param_props['min'], param_props['max'])
            
        elif param_props['distribution'] == 'lognormal':
            mu = np.log(param_props['mean']**2 / np.sqrt(param_props['std']**2 + param_props['mean']**2))
            sigma = np.sqrt(np.log(1 + (param_props['std']/param_props['mean'])**2))
            raw_samples = rng.lognormal(mu, sigma, n_samples)
            samples[param_name] = np.clip(raw_samples, param_props['min'], param_props['max'])
            
        elif param_props['distribution'] == 'uniform':
            samples[param_name] = rng.uniform(param_props['min'], param_props['max'], n_samples)
            
        elif param_props['distribution'] == 'triangular':
            samples[param_name] = rng.triangular(param_props['min'], param_props['mean'], param_props['max'], n_samples)
            
        elif param_props['distribution'] == 'pert':
            a = param_props['min']
            m = param_props['most_likely']
            b = param_props['max']
            samples[param_name] = sample_pert(a, m, b, size=n_samples, rng=rng)
    
    return samples

def calculate_co2_storage_formula1(samples):
    """Calculate CO2 storage capacity using Formula 1: MCO2 = VPV × (1 − Swiir) × B × ρCO2 × E"""
    return samples['VPV'] * (1 - samples['Swiir']) * samples['B'] * samples['ρCO2'] * samples['E']

def calculate_co2_storage_formula2(samples):
    """Calculate CO2 storage capacity using Formula 2: MCO2 = VPV × ρCO2 × E"""
    return samples['VPV'] * samples['ρCO2'] * samples['E']

def calculate_co2_storage_formula3(samples):
    """Calculate CO2 storage capacity using Formula 3: MCO2 = A × h × NTG × φ × ρCO2 × E"""
    return samples['A'] * samples['h'] * samples['NTG'] * samples['φ'] * samples['ρCO2'] * samples['E']

def run_monte_carlo_simulation(parameters, n_samples=10000):
    """Run complete Monte Carlo simulation for all three formulas."""
    # Generate parameter samples
    samples = generate_samples(parameters, n_samples)
    
    # Calculate CO2 storage capacity for each formula
    results = {}
    results['Formula1'] = calculate_co2_storage_formula1(samples)
    results['Formula2'] = calculate_co2_storage_formula2(samples)
    results['Formula3'] = calculate_co2_storage_formula3(samples)
    
    # Add parameter samples to results
    results.update(samples)
    
    return results, samples

def calculate_sensitivity_analysis(results, samples, target_formula='Formula1'):
    """Calculate sensitivity analysis using correlation coefficients."""
    target_values = results[target_formula]
    
    # Calculate correlation with each parameter
    sensitivities = {}
    for param_name in samples.keys():
        if param_name != target_formula:
            correlation = np.corrcoef(samples[param_name], target_values)[0, 1]
            sensitivities[param_name] = abs(correlation)
    
    # Sort by sensitivity
    sorted_sensitivities = sorted(sensitivities.items(), key=lambda x: x[1], reverse=True)
    
    return sorted_sensitivities

def main():
    # Header
    st.markdown('<h1 class="main-header">🌍 CO2 Storage Monte Carlo Simulation Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar for parameter controls
    st.sidebar.header("🎛️ Simulation Parameters")
    
    # Number of samples
    n_samples = st.sidebar.slider("Number of Monte Carlo Samples", 1000, 50000, 10000, 1000)
    
    st.sidebar.markdown("---")
    st.sidebar.header("📊 Parameter Distributions")
    
    # Distribution type selector
    distribution_type = st.sidebar.selectbox(
        "Distribution Type for All Parameters",
        ["triangular", "normal", "lognormal", "uniform", "pert"],
        help="Choose the probability distribution for all parameters"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.header("🔧 Parameter Values")
    
    # Parameter input controls
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        st.markdown("**Pore Volume (VPV)**")
        vpv_min = st.number_input("Min VPV", value=500000, step=10000, key="vpv_min")
        vpv_most_likely = st.number_input("Most Likely VPV", value=1000000, step=10000, key="vpv_most_likely")
        vpv_max = st.number_input("Max VPV", value=2000000, step=10000, key="vpv_max")
        
        st.markdown("**Water Saturation (Swiir)**")
        swiir_min = st.number_input("Min Swiir", value=0.15, min_value=0.0, max_value=1.0, step=0.01, key="swiir_min")
        swiir_most_likely = st.number_input("Most Likely Swiir", value=0.25, min_value=0.0, max_value=1.0, step=0.01, key="swiir_most_likely")
        swiir_max = st.number_input("Max Swiir", value=0.35, min_value=0.0, max_value=1.0, step=0.01, key="swiir_max")
        
        st.markdown("**Formation Volume Factor (B)**")
        b_min = st.number_input("Min B", value=1.0, min_value=0.5, max_value=2.0, step=0.01, key="b_min")
        b_most_likely = st.number_input("Most Likely B", value=1.05, min_value=0.5, max_value=2.0, step=0.01, key="b_most_likely")
        b_max = st.number_input("Max B", value=1.1, min_value=0.5, max_value=2.0, step=0.01, key="b_max")
        
        st.markdown("**CO2 Density (ρCO2)**")
        rho_min = st.number_input("Min ρCO2", value=700, step=10, key="rho_min")
        rho_most_likely = st.number_input("Most Likely ρCO2", value=800, step=10, key="rho_most_likely")
        rho_max = st.number_input("Max ρCO2", value=900, step=10, key="rho_max")
    
    with col2:
        st.markdown("**Storage Efficiency (E)**")
        e_min = st.number_input("Min E", value=0.10, min_value=0.0, max_value=1.0, step=0.01, key="e_min")
        e_most_likely = st.number_input("Most Likely E", value=0.15, min_value=0.0, max_value=1.0, step=0.01, key="e_most_likely")
        e_max = st.number_input("Max E", value=0.20, min_value=0.0, max_value=1.0, step=0.01, key="e_max")
        
        st.markdown("**Area (A)**")
        a_min = st.number_input("Min A", value=700000, step=10000, key="a_min")
        a_most_likely = st.number_input("Most Likely A", value=1000000, step=10000, key="a_most_likely")
        a_max = st.number_input("Max A", value=1500000, step=10000, key="a_max")
        
        st.markdown("**Thickness (h)**")
        h_min = st.number_input("Min h", value=35, step=1, key="h_min")
        h_most_likely = st.number_input("Most Likely h", value=50, step=1, key="h_most_likely")
        h_max = st.number_input("Max h", value=70, step=1, key="h_max")
        
        st.markdown("**Net-to-Gross (NTG)**")
        ntg_min = st.number_input("Min NTG", value=0.60, min_value=0.0, max_value=1.0, step=0.01, key="ntg_min")
        ntg_most_likely = st.number_input("Most Likely NTG", value=0.75, min_value=0.0, max_value=1.0, step=0.01, key="ntg_most_likely")
        ntg_max = st.number_input("Max NTG", value=0.90, min_value=0.0, max_value=1.0, step=0.01, key="ntg_max")
        
        st.markdown("**Porosity (φ)**")
        phi_min = st.number_input("Min φ", value=0.15, min_value=0.0, max_value=1.0, step=0.01, key="phi_min")
        phi_most_likely = st.number_input("Most Likely φ", value=0.20, min_value=0.0, max_value=1.0, step=0.01, key="phi_most_likely")
        phi_max = st.number_input("Max φ", value=0.25, min_value=0.0, max_value=1.0, step=0.01, key="phi_max")
    
    # Run simulation button
    if st.sidebar.button("🚀 Run Monte Carlo Simulation", type="primary"):
        with st.spinner("Running Monte Carlo simulation..."):
            # Create parameters dictionary
            user_parameters = {
                'VPV': {'min': vpv_min, 'max': vpv_max, 'most_likely': vpv_most_likely, 'distribution': distribution_type},
                'Swiir': {'min': swiir_min, 'max': swiir_max, 'most_likely': swiir_most_likely, 'distribution': distribution_type},
                'B': {'min': b_min, 'max': b_max, 'most_likely': b_most_likely, 'distribution': distribution_type},
                'ρCO2': {'min': rho_min, 'max': rho_max, 'most_likely': rho_most_likely, 'distribution': distribution_type},
                'E': {'min': e_min, 'max': e_max, 'most_likely': e_most_likely, 'distribution': distribution_type},
                'A': {'min': a_min, 'max': a_max, 'most_likely': a_most_likely, 'distribution': distribution_type},
                'h': {'min': h_min, 'max': h_max, 'most_likely': h_most_likely, 'distribution': distribution_type},
                'NTG': {'min': ntg_min, 'max': ntg_max, 'most_likely': ntg_most_likely, 'distribution': distribution_type},
                'φ': {'min': phi_min, 'max': phi_max, 'most_likely': phi_most_likely, 'distribution': distribution_type}
            }
            
            # Calculate mean and standard deviation for all parameters
            parameters = {}
            for param_name, param_props in user_parameters.items():
                min_val = param_props['min']
                max_val = param_props['max']
                most_likely = param_props['most_likely']
                
                if distribution_type == 'triangular':
                    mean, std = calculate_triangular_stats(min_val, max_val, most_likely)
                else:
                    mean = most_likely
                    std = (max_val - min_val) / 6  # Approximate for other distributions
                
                parameters[param_name] = {
                    'mean': mean, 'std': std, 'min': min_val, 'max': max_val,
                    'most_likely': param_props['most_likely'],  # Preserve most_likely value
                    'distribution': param_props['distribution']
                }
            
            # Run simulation
            results, samples = run_monte_carlo_simulation(parameters, n_samples)
            
            # Store results in session state
            st.session_state.results = results
            st.session_state.samples = samples
            st.session_state.parameters = parameters
            st.session_state.n_samples = n_samples
            
            st.success(f"✅ Simulation completed successfully with {n_samples:,} samples!")
    
    # Display results if available
    if 'results' in st.session_state:
        results = st.session_state.results
        samples = st.session_state.samples
        parameters = st.session_state.parameters
        n_samples = st.session_state.n_samples
        
        # Calculate statistics
        formulas = ['Formula1', 'Formula2', 'Formula3']
        formula_names = ['VPV×(1-Swiir)×B×ρCO2×E', 'VPV×ρCO2×E', 'A×h×NTG×φ×ρCO2×E']
        
        stats_summary = {}
        for i, formula in enumerate(formulas):
            values = results[formula]
            stats_summary[formula] = {
                'Mean': np.mean(values),
                'Median': np.median(values),
                'Std': np.std(values),
                'Min': np.min(values),
                'Max': np.max(values),
                'P10': np.percentile(values, 10),
                'P50': np.percentile(values, 50),
                'P90': np.percentile(values, 90),
                'CV': np.std(values) / np.mean(values)
            }
        
        # Display formulas
        st.markdown("---")
        st.header("📐 CO2 Storage Formulas")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="formula-box">', unsafe_allow_html=True)
            st.markdown("**Formula 1:** MCO2 = VPV × (1 − Swiir) × B × ρCO2 × E")
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="formula-box">', unsafe_allow_html=True)
            st.markdown("**Formula 2:** MCO2 = VPV × ρCO2 × E")
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="formula-box">', unsafe_allow_html=True)
            st.markdown("**Formula 3:** MCO2 = A × h × NTG × φ × ρCO2 × E")
            st.markdown("</div>", unsafe_allow_html=True)
        
        # Key metrics
        st.markdown("---")
        st.header("📊 Key Results")
        
        col1, col2, col3 = st.columns(3)
        for i, formula in enumerate(formulas):
            with [col1, col2, col3][i]:
                st.markdown(f'<div class="metric-card">', unsafe_allow_html=True)
                st.metric(
                    label=f"Formula {i+1} - Mean CO2 Storage",
                    value=f"{stats_summary[formula]['Mean']:,.0f} kg",
                    delta=f"{stats_summary[formula]['Mean']/1000:.1f} tonnes"
                )
                st.markdown(f"**P10-P90 Range:** {stats_summary[formula]['P10']:,.0f} - {stats_summary[formula]['P90']:,.0f} kg")
                st.markdown(f"**Coefficient of Variation:** {stats_summary[formula]['CV']:.3f}")
                st.markdown("</div>", unsafe_allow_html=True)
        
        # Detailed statistics table
        st.markdown("---")
        st.header("📋 Detailed Statistics")
        
        summary_data = []
        for i, formula in enumerate(formulas):
            summary_data.append({
                'Formula': formula_names[i],
                'Mean (kg)': f"{stats_summary[formula]['Mean']:,.0f}",
                'P10 (kg)': f"{stats_summary[formula]['P10']:,.0f}",
                'P50 (kg)': f"{stats_summary[formula]['P50']:,.0f}",
                'P90 (kg)': f"{stats_summary[formula]['P90']:,.0f}",
                'Std Dev (kg)': f"{stats_summary[formula]['Std']:,.0f}",
                'CV': f"{stats_summary[formula]['CV']:.3f}",
                'Min (kg)': f"{stats_summary[formula]['Min']:,.0f}",
                'Max (kg)': f"{stats_summary[formula]['Max']:,.0f}"
            })
        
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)
        
        # Visualizations
        st.markdown("---")
        st.header("📈 Visualizations")
        
        # Create tabs for different visualizations
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Histograms & Distributions", "📦 Box Plots & CDFs", "🔥 Correlation Matrix", "🎯 Sensitivity Analysis"])
        
        with tab1:
            # Histograms
            fig = make_subplots(
                rows=1, cols=3,
                subplot_titles=formula_names,
                specs=[[{"type": "histogram"}, {"type": "histogram"}, {"type": "histogram"}]]
            )
            
            for i, formula in enumerate(formulas):
                fig.add_trace(
                    go.Histogram(
                        x=results[formula],
                        nbinsx=50,
                        name=formula_names[i],
                        opacity=0.7,
                        marker_color=f'rgb({50 + i*70}, {100 + i*50}, {150 + i*30})'
                    ),
                    row=1, col=i+1
                )
                
                # Add mean and median lines
                fig.add_vline(x=stats_summary[formula]['Mean'], line_dash="dash", line_color="red", 
                             annotation_text="Mean", row=1, col=i+1)
                fig.add_vline(x=stats_summary[formula]['P50'], line_dash="dash", line_color="green", 
                             annotation_text="P50", row=1, col=i+1)
            
            fig.update_layout(
                title_text="CO2 Storage Capacity Distributions",
                height=500,
                showlegend=False
            )
            
            for i in range(3):
                fig.update_xaxes(title_text="CO2 Storage Capacity (kg)", row=1, col=i+1)
                fig.update_yaxes(title_text="Frequency", row=1, col=i+1)
            
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            # Box plots and CDFs
            col1, col2 = st.columns(2)
            
            with col1:
                # Box plot
                fig_box = go.Figure()
                for i, formula in enumerate(formulas):
                    fig_box.add_trace(go.Box(
                        y=results[formula],
                        name=formula_names[i],
                        marker_color=f'rgb({50 + i*70}, {100 + i*50}, {150 + i*30})'
                    ))
                
                fig_box.update_layout(
                    title="Comparison of All Formulas",
                    yaxis_title="CO2 Storage Capacity (kg)",
                    height=400
                )
                st.plotly_chart(fig_box, use_container_width=True)
            
            with col2:
                # CDFs
                fig_cdf = go.Figure()
                for i, formula in enumerate(formulas):
                    sorted_values = np.sort(results[formula])
                    cumulative_prob = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
                    
                    fig_cdf.add_trace(go.Scatter(
                        x=sorted_values,
                        y=cumulative_prob,
                        mode='lines',
                        name=formula_names[i],
                        line=dict(width=2, color=f'rgb({50 + i*70}, {100 + i*50}, {150 + i*30})')
                    ))
                
                fig_cdf.update_layout(
                    title="Cumulative Distribution Functions",
                    xaxis_title="CO2 Storage Capacity (kg)",
                    yaxis_title="Cumulative Probability",
                    height=400
                )
                st.plotly_chart(fig_cdf, use_container_width=True)
        
        with tab3:
            # Correlation matrix
            param_names = ['VPV', 'Swiir', 'B', 'ρCO2', 'E']
            correlation_matrix = np.corrcoef([results[param] for param in param_names])
            
            fig_corr = go.Figure(data=go.Heatmap(
                z=correlation_matrix,
                x=param_names,
                y=param_names,
                colorscale='RdBu_r',
                zmid=0,
                text=np.round(correlation_matrix, 2),
                texttemplate="%{text}",
                textfont={"size": 12}
            ))
            
            fig_corr.update_layout(
                title="Parameter Correlation Matrix (Formula 1)",
                height=500
            )
            
            st.plotly_chart(fig_corr, use_container_width=True)
        
        with tab4:
            # Sensitivity analysis
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Parameter Sensitivity Analysis")
                
                # Calculate sensitivity for Formula 1
                sensitivities_f1 = calculate_sensitivity_analysis(results, samples, 'Formula1')
                param_names = [item[0] for item in sensitivities_f1]
                sensitivity_values = [item[1] for item in sensitivities_f1]
                
                # Create sensitivity bar chart
                fig_sens = go.Figure(data=go.Bar(
                    x=param_names,
                    y=sensitivity_values,
                    marker_color='skyblue',
                    text=[f'{val:.3f}' for val in sensitivity_values],
                    textposition='auto'
                ))
                
                fig_sens.update_layout(
                    title="Parameter Sensitivity - Formula 1",
                    xaxis_title="Parameters",
                    yaxis_title="Absolute Correlation Coefficient",
                    height=400
                )
                
                st.plotly_chart(fig_sens, use_container_width=True)
            
            with col2:
                st.subheader("Sensitivity Rankings")
                
                # Display sensitivity rankings
                for i, (param, sensitivity) in enumerate(sensitivities_f1):
                    st.markdown(f"**{i+1}.** {param}: {sensitivity:.3f}")
                
                st.markdown("---")
                st.markdown("**Interpretation:**")
                st.markdown("Higher values indicate parameters that have greater influence on CO2 storage capacity.")
        
        # Risk analysis
        st.markdown("---")
        st.header("⚠️ Risk Analysis & Confidence Intervals")
        
        confidence_levels = [0.80, 0.85, 0.90, 0.95, 0.99]
        
        col1, col2, col3 = st.columns(3)
        for i, formula in enumerate(formulas):
            with [col1, col2, col3][i]:
                st.markdown(f"**{formula_names[i]}**")
                values = results[formula]
                
                for conf_level in confidence_levels:
                    alpha = 1 - conf_level
                    lower_percentile = (alpha / 2) * 100
                    upper_percentile = (1 - alpha / 2) * 100
                    
                    lower_bound = np.percentile(values, lower_percentile)
                    upper_bound = np.percentile(values, upper_percentile)
                    
                    st.markdown(f"{conf_level*100:.0f}% CI: [{lower_bound:,.0f}, {upper_bound:,.0f}] kg")
                
                # Risk metrics
                mean_val = np.mean(values)
                std_val = np.std(values)
                var_5 = np.percentile(values, 5)
                
                st.markdown(f"**VaR (5%):** {var_5:,.0f} kg")
                st.markdown(f"**Mean ± 1σ:** [{mean_val-std_val:,.0f}, {mean_val+std_val:,.0f}] kg")
        
        # Export options
        st.markdown("---")
        st.header("💾 Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Create results DataFrame
            results_df = pd.DataFrame({
                'Formula1': results['Formula1'],
                'Formula2': results['Formula2'],
                'Formula3': results['Formula3']
            })
            
            # Add parameter samples
            for param_name in samples.keys():
                results_df[param_name] = samples[param_name]
            
            # Download button for detailed results
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Detailed Results (CSV)",
                data=csv,
                file_name=f'co2_storage_detailed_results_{n_samples}_samples.csv',
                mime='text/csv'
            )
        
        with col2:
            # Download button for summary
            summary_csv = summary_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Summary Statistics (CSV)",
                data=summary_csv,
                file_name=f'co2_storage_summary_{n_samples}_samples.csv',
                mime='text/csv'
            )
    
    else:
        # Initial state - show instructions
        st.markdown("---")
        st.info("👈 **Use the sidebar to configure your simulation parameters and click 'Run Monte Carlo Simulation' to start!**")
        
        # Show parameter descriptions
        st.markdown("---")
        st.header("📚 Parameter Descriptions")
        
        param_descriptions = {
            'VPV': 'Pore volume - total volume of pore space in the reservoir',
            'Swiir': 'Irreducible water saturation - minimum water content that cannot be displaced',
            'B': 'Formation volume factor - ratio of reservoir volume to surface volume',
            'ρCO2': 'CO2 density - mass per unit volume of CO2 at reservoir conditions',
            'E': 'Storage efficiency factor - fraction of pore space that can be filled with CO2',
            'A': 'Area - areal extent of the storage formation',
            'h': 'Thickness - vertical thickness of the storage formation',
            'NTG': 'Net-to-gross ratio - ratio of reservoir rock to total rock volume',
            'φ': 'Porosity - fraction of rock volume that is pore space'
        }
        
        for param, desc in param_descriptions.items():
            st.markdown(f"**{param}:** {desc}")

if __name__ == "__main__":
    main()