with alert_incident_mapping as
(
SELECT distinct id as alert_id,
date(created_at) as alert_date,
date(created_at + interval '330' minute) as created_at_ist_date,
created_at + interval '330' minute as created_at_ist,
resolution_reason,
center_service_id,
case when feedback_id is null then 'no_feedback' else 'feedback_provided' end as feedback_check_1,
is_correct as alert_feedback,
arrayJoin(
    JSONExtract(
        ifNull(incident_ids, '{"defectIds": []}'),
        'defectIds',
        'Array(String)'
    )
) AS incident_id

FROM cf_analytics_ops_tower.alerts a
left join
(
select distinct id, created_by, is_correct
from cf_analytics_ops_tower.alert_feedbacks
) b
on a.feedback_id=b.id
WHERE lower(title) LIKE '%person detected%' --and center_service_id='1999'
and resolved_by not in ('system-auto-close')
and date(created_at +interval '330' minute) between date('2026-04-11') and date('2026-04-14')
 --AND id = '842217f8-2550-4b0c-807b-c8ca1f0bbecd'
--LIMIT 100
)
, incident_event_mapping as
(
SELECT distinct
    incidents.id AS incident_id,
    JSONExtractString(evidence_item, 'id') AS evidence_id
FROM control_tower.incidents
ARRAY JOIN
    JSONExtractArrayRaw(assumeNotNull(evidence)) AS evidence_item
WHERE name= 'person_detected_post_center_closure'
and date(created_at +interval '330' minute) between date('2026-04-11') and date('2026-04-14')
--and id = '8c8f5035-e322-4e05-ba38-5c2e01193fee'
--LIMIT 100
)
, event_id_map as
(
SELECT distinct
--* ,
event_id,evidence_url,
data.metadata.camera_id as camera_id,
toDateTime(event_time_ms/1000) as utc_time,
date(toDateTime(event_time_ms/1000)) as event_Date
from control_tower.event_store
where event_type='LLM'
and observation='person_detection'
and date(toDateTime(event_time_ms/1000)+interval '330' minute) between date('2026-04-11') and date('2026-04-14')
--and data.metadata.center_service_id='1999'
--and event_id='a24dddbf-c26c-479a-89a3-a9d762ab9c77'
--where event_id='8c8f5035-e322-4e05-ba38-5c2e01193fee'
)

select
    alert_incident_mapping.alert_id,
    min(alert_incident_mapping.created_at_ist) as created_at_ist,
    any(alert_incident_mapping.center_service_id) as center_service_id,
    any(alert_incident_mapping.resolution_reason) as resolution_reason,
    any(alert_incident_mapping.feedback_check_1) as feedback_status,
    any(alert_incident_mapping.alert_feedback) as alert_feedback,
    any(event_id_map.camera_id) as camera_id,
    any(event_id_map.evidence_url) as sample_evidence_url,
    count(distinct incident_event_mapping.incident_id) as incident_count
from alert_incident_mapping
left join incident_event_mapping
    on alert_incident_mapping.incident_id = incident_event_mapping.incident_id
left join event_id_map
    on toUUIDOrNull(incident_event_mapping.evidence_id) = event_id_map.event_id
group by alert_incident_mapping.alert_id