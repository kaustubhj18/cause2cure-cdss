import os, sys, shutil, uuid, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Make copy of cdss.db to blackbook_assets/sim_cdss.db
shutil.copy('cdss.db', 'blackbook_assets/sim_cdss.db')
os.environ['DATABASE_URL'] = 'sqlite:///D:/MAJOR PROJECT/blackbook_assets/sim_cdss.db'

from database import SessionLocal, Patient, Outcome, ModelVersion, RetrainRun, set_setting, get_setting
from retrain_engine import execute_retrain_pipeline

db = SessionLocal()

# 1. Simulate 50 verified doctor entries with balanced outcomes
print('Inserting 50 simulated doctor entries with verified outcomes...')
for i in range(50):
    p = Patient(
        id=str(uuid.uuid4()),
        age=50.0 + (i % 20),
        gender=i % 2,
        bmi=24.0 + (i % 8),
        hba1c_v1=7.0 + (i % 3),
        glucose_v1=150.0 + (i * 2),
        bp_v1=120.0 + (i % 20),
        metformin_v1=1, sulfonylurea_v1=0, dpp4_v1=0, sglt2_v1=0, insulin_v1=0,
        adherence=1, diet=1, exercise=1,
        source='simulated', is_holdout=False
    )
    db.add(p)
    out = Outcome(
        id=str(uuid.uuid4()),
        patient_id=p.id,
        outcome_label=i % 2, # 25 effective, 25 not effective
        followup_hba1c=6.5 if (i % 2 == 0) else 7.8,
        followup_timepoint='v2',
        recorded_by='SimulatedDr'
    )
    db.add(out)
db.commit()

print(f'Total outcomes in simulation DB: {db.query(Outcome).count()}')

# 2. Run retrain pipeline on simulation DB
print('\nExecuting retrain pipeline on simulation DB...')
res = execute_retrain_pipeline(db, trigger_type='manual')
print('Retrain Result:')
print(json.dumps(res, indent=2))

# 3. Test rollback
print('\nTesting rollback...')
from api import rollback_model_version
# Call rollback
rb_res = rollback_model_version(db=db)
print('Rollback Result:')
print(json.dumps(rb_res, indent=2))

db.close()

