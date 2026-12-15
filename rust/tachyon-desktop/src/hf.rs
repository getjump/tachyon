//! Hugging Face downloads shared with `tachyon-cli` (`tachyon-hf`). This
//! module keeps the desktop's background job registry around the shared
//! downloader and re-exports the rest for the app, board and storage code.

pub use tachyon_hf::*;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct Downloads {
    jobs: Mutex<BTreeMap<String, Arc<Job>>>,
}

impl Downloads {
    pub fn start(
        &self,
        id: &str,
        repo: &str,
        revision: &str,
        dest: PathBuf,
        hub: Hub,
    ) -> Result<(), String> {
        let mut jobs = self.jobs.lock().unwrap();
        if jobs
            .get(id)
            .is_some_and(|j| matches!(j.phase(), Phase::Listing | Phase::Downloading))
        {
            return Err("already downloading".into());
        }
        let job = Job::new(id, repo, revision, dest);
        jobs.insert(id.into(), job.clone());
        tauri::async_runtime::spawn(async move {
            tachyon_hf::execute(&job, &hub).await;
        });
        Ok(())
    }

    pub fn cancel(&self, id: &str) {
        if let Some(j) = self.jobs.lock().unwrap().get(id) {
            j.cancel();
        }
    }

    pub fn dismiss(&self, id: &str) {
        let mut jobs = self.jobs.lock().unwrap();
        if jobs
            .get(id)
            .is_some_and(|j| !matches!(j.phase(), Phase::Listing | Phase::Downloading))
        {
            jobs.remove(id);
        }
    }

    pub fn is_active(&self, id: &str) -> bool {
        self.jobs
            .lock()
            .unwrap()
            .get(id)
            .is_some_and(|j| matches!(j.phase(), Phase::Listing | Phase::Downloading))
    }

    pub fn views(&self) -> Vec<JobView> {
        self.jobs
            .lock()
            .unwrap()
            .values()
            .map(|j| j.view())
            .collect()
    }

    pub fn cancel_all(&self) {
        for j in self.jobs.lock().unwrap().values() {
            j.cancel();
        }
    }
}
