export type Metric = {model:string;rows:number;mae_eur_m:number;rmse_eur_m:number;median_ae_eur_m:number;r2:number|null;mean_signed_error_eur_m:number};
export type Overview = {records:number;unique_players:number;archive_start:string;archive_end:string;history_coverage_pct:number;routes:Record<string,number>;v1_metrics:Metric;v2_metrics:Metric;note:string};
export type Player = {player_id:string;name:string;club:string;position:string;valuation_date:string;prior_date:string|null;route:string;advanced_available:boolean;published_value_eur:number;previous_value_eur:number|null;v1_estimate_eur:number;v2_hybrid_eur:number;predicted_change_eur:number|null;v1_absolute_error_eur:number;v2_absolute_error_eur:number;days_before_archive_cutoff?:number};
export type SearchResult = {archive_cutoff:string;total:number;offset:number;limit:number;items:Player[];note:string};
export type Coverage = {overall:{records:number;opta_usable:number;understat_usable:number;both_usable:number;opta_coverage_pct:number;understat_coverage_pct:number;both_coverage_pct:number};note?:string};
export type Evaluation = {metrics:Metric[];note:string};
export type Valuation = {valuation_date:string;market_value_in_eur:number;v1_prediction_eur:number|null;hybrid_V2C_90d_eur:number|null;club:string};
export type Performance = {valuation_date:string;appearances_365d:number;minutes_played_365d:number;goals_365d:number;assists_365d:number;goals_per90:number|null;assists_per90:number|null;age:number|null};
export type Advanced = {valuation_date:string;opta:Record<string,number|boolean|null>;understat:Record<string,number|boolean|null>};
export type Fee = {valuation_date:string;conditional_positive_fee_eur:number;published_value_eur:number;ratio:number;note:string};
export type Contract = {listed_expiry_date:string|null;audit_as_of:string;audited_contract_status:string;manual_free_agent_at_audit_date:boolean;archived_club:string|null};
export type Explanation = {available:boolean;reason:string|null;explanation:{prior_value_eur_m:number;base_residual_eur_m:number;shap_sum_eur_m:number;clipping_adjustment_eur_m:number;prediction_eur:number;contributions:{feature:string;shap_eur_m:number}[]}|null;note:string};
export async function get<T>(path:string,signal?:AbortSignal):Promise<T>{
 const response=await fetch('/api/v1'+path,{signal,headers:{Accept:'application/json'}});
 if(!response.ok) throw new Error(`API request failed (${response.status}): ${path}`);
 return await response.json() as T;
}
export const money=(n:number|null|undefined)=>n==null?'Not available':`${n<0?'−':''}€${(Math.abs(n)/1e6).toFixed(2)}M`;
export const fmt=(n:number|null|undefined,digits=0)=>n==null?'—':n.toLocaleString('en-GB',{maximumFractionDigits:digits});
export const routeLabel=(s:string)=>({advanced_history:'Advanced V2C',basic_history:'Basic V2C',v1_performance_only:'V1 fallback — no prior value'} as Record<string,string>)[s]??s;
export const modelLabel=(s:string)=>({hybrid_V2C_90d:'V2C hybrid',hybrid_HGB_absolute_loss:'Absolute-loss hybrid',prior_or_v1:'Previous value / V1 fallback',v1_prediction:'V1 performance model'} as Record<string,string>)[s]??s;
