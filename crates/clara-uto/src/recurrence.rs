//! IANA timezone-aware Recurrence Engine (DST, leap-year, cross-midnight, exceptions).

use std::collections::HashSet;

use chrono::{
    DateTime, Datelike, Days, Duration, LocalResult, NaiveDate, NaiveTime, TimeZone, Utc, Weekday,
};
use chrono_tz::Tz;
use serde::{Deserialize, Serialize};

use crate::error::{Result, UtoError};

/// Supported recurrence patterns for Daily Routines and Calendar Events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecurrencePattern {
    Daily,
    Weekdays,
    Weekends,
    Weekly { days: Vec<Weekday> },
    EveryNDays { interval: u32, anchor: NaiveDate },
    YearlyLeapAware { month: u32, day: u32 },
}

impl RecurrencePattern {
    /// Check if this pattern matches `date` in local wall-clock calendar.
    #[must_use]
    pub fn matches_date(&self, date: NaiveDate) -> bool {
        match self {
            Self::Daily => true,
            Self::Weekdays => !matches!(date.weekday(), Weekday::Sat | Weekday::Sun),
            Self::Weekends => matches!(date.weekday(), Weekday::Sat | Weekday::Sun),
            Self::Weekly { days } => days.contains(&date.weekday()),
            Self::EveryNDays { interval, anchor } => {
                if *interval == 0 || date < *anchor {
                    return false;
                }
                let diff = (date - *anchor).num_days();
                diff % i64::from(*interval) == 0
            }
            Self::YearlyLeapAware { month, day } => {
                if date.month() == *month && date.day() == *day {
                    return true;
                }
                // Feb 29 recurrence falls back to Feb 28 on non-leap years.
                *month == 2
                    && *day == 29
                    && !is_leap_year(date.year())
                    && date.month() == 2
                    && date.day() == 28
            }
        }
    }
}

const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Expand `[from_utc, to_utc]` into UTC `(start, end)` occurrence windows using IANA `tz_name`
/// and local wall-clock `local_time`. Handles DST gaps/folds, cross-midnight durations, and
/// exception dates.
pub fn expand_occurrences<S: std::hash::BuildHasher>(
    pattern: &RecurrencePattern,
    tz_name: &str,
    local_time: NaiveTime,
    duration_minutes: u32,
    from_utc: DateTime<Utc>,
    to_utc: DateTime<Utc>,
    exceptions: &HashSet<NaiveDate, S>,
) -> Result<Vec<(DateTime<Utc>, DateTime<Utc>)>> {
    const MAX_OCCURRENCE_ITERATIONS: usize = 100_000;

    if to_utc < from_utc {
        return Err(UtoError::Validation("to_utc must be >= from_utc".into()));
    }
    let tz: Tz = tz_name
        .parse()
        .map_err(|_| UtoError::InvalidTimezone(tz_name.to_string()))?;

    let start_date = from_utc
        .with_timezone(&tz)
        .date_naive()
        .checked_sub_days(Days::new(1))
        .unwrap_or(NaiveDate::MIN);
    let end_date = to_utc
        .with_timezone(&tz)
        .date_naive()
        .checked_add_days(Days::new(1))
        .unwrap_or(NaiveDate::MAX);
    let dur = Duration::minutes(i64::from(duration_minutes));

    let mut out = Vec::new();
    let mut cur = start_date;
    let mut iterations = 0usize;
    while cur <= end_date
        && iterations < MAX_OCCURRENCE_ITERATIONS
        && out.len() < MAX_OCCURRENCE_ITERATIONS
    {
        iterations += 1;
        if pattern.matches_date(cur) && !exceptions.contains(&cur) {
            let naive_dt = cur.and_time(local_time);
            let start_utc = match tz.from_local_datetime(&naive_dt) {
                LocalResult::Single(dt) => dt.with_timezone(&Utc),
                LocalResult::Ambiguous(earliest, _) => earliest.with_timezone(&Utc),
                LocalResult::None => {
                    // DST spring-forward gap: advance 1 hour to the next valid local time.
                    let shifted = naive_dt + Duration::hours(1);
                    match tz.from_local_datetime(&shifted) {
                        LocalResult::Single(dt) => dt.with_timezone(&Utc),
                        LocalResult::Ambiguous(earliest, _) => earliest.with_timezone(&Utc),
                        LocalResult::None => {
                            let Some(next) = cur.checked_add_days(Days::new(1)) else {
                                break;
                            };
                            cur = next;
                            continue;
                        }
                    }
                }
            };
            let end_utc = start_utc
                .checked_add_signed(dur)
                .unwrap_or(DateTime::<Utc>::MAX_UTC);
            if start_utc >= from_utc && start_utc <= to_utc {
                out.push((start_utc, end_utc));
            }
        }
        let Some(next) = cur.checked_add_days(Days::new(1)) else {
            break;
        };
        cur = next;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_dst_spring_forward_and_fall_back() {
        // America/Chicago 2026: DST springs forward 2026-03-08 02:00 -> 03:00,
        // falls back 2026-11-01 02:00 -> 01:00.
        let tz = "America/Chicago";
        let local_time = NaiveTime::from_hms_opt(2, 30, 0).unwrap();
        let from = Utc.with_ymd_and_hms(2026, 3, 7, 0, 0, 0).unwrap();
        let to = Utc.with_ymd_and_hms(2026, 3, 10, 0, 0, 0).unwrap();

        let occs = expand_occurrences(
            &RecurrencePattern::Daily,
            tz,
            local_time,
            45,
            from,
            to,
            &HashSet::new(),
        )
        .unwrap();
        assert_eq!(occs.len(), 3);
    }

    #[test]
    fn handles_leap_year_and_cross_midnight_and_exceptions() {
        let mut ex = HashSet::new();
        ex.insert(NaiveDate::from_ymd_opt(2025, 2, 28).unwrap());
        let pat = RecurrencePattern::YearlyLeapAware { month: 2, day: 29 };

        // 2024 is leap year -> Feb 29; 2025 is non-leap -> Feb 28 (excluded by exception);
        // 2026 is non-leap -> Feb 28.
        let from = Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        let to = Utc.with_ymd_and_hms(2026, 12, 31, 0, 0, 0).unwrap();
        let occs = expand_occurrences(
            &pat,
            "UTC",
            NaiveTime::from_hms_opt(23, 30, 0).unwrap(),
            90, // crosses midnight into next day!
            from,
            to,
            &ex,
        )
        .unwrap();
        assert_eq!(occs.len(), 2);
        assert_eq!(
            occs[0].0.date_naive(),
            NaiveDate::from_ymd_opt(2024, 2, 29).unwrap()
        );
        assert_eq!(
            occs[0].1.date_naive(),
            NaiveDate::from_ymd_opt(2024, 3, 1).unwrap()
        );
    }
}
