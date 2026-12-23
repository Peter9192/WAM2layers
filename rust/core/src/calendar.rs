//! Dates and times.
//!
//! The model counts time in milliseconds since 1900-01-01 in the calendar of the data. Dates are
//! only needed to read the config, find files, and write logs.

use crate::{fail, Error, Result};

/// Milliseconds since 1900-01-01T00:00.
pub type Time = i64;
pub const SECOND: Time = 1000;
pub const DAY: Time = 24 * 3600 * SECOND;

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Calendar {
    #[default]
    Standard,
    NoLeap,
    AllLeap,
    Days360,
}

pub struct Date {
    pub year: i64,
    pub month: i64,
    pub day: i64,
    pub hour: i64,
    pub minute: i64,
    pub second: i64,
}

impl Calendar {
    pub fn from_name(name: &str) -> Result<Calendar> {
        Ok(match name {
            // The same since 1582
            "standard" | "gregorian" | "proleptic_gregorian" => Calendar::Standard,
            "noleap" | "365_day" => Calendar::NoLeap,
            "all_leap" | "366_day" => Calendar::AllLeap,
            "360_day" => Calendar::Days360,
            _ => fail!("Calendar '{name}' is not supported"),
        })
    }

    fn is_leap(self, year: i64) -> bool {
        match self {
            Calendar::Standard => (year % 4 == 0 && year % 100 != 0) || year % 400 == 0,
            Calendar::AllLeap => true,
            _ => false,
        }
    }

    fn days_in_month(self, year: i64, month: i64) -> i64 {
        match month {
            _ if self == Calendar::Days360 => 30,
            2 if self.is_leap(year) => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        }
    }

    fn days_in_year(self, year: i64) -> i64 {
        (1..=12).map(|month| self.days_in_month(year, month)).sum()
    }

    /// Read a date such as `2021-07-01T00:00`, `2021-07-01 00:00:00.0` or `2021-07-01`.
    pub fn parse(self, text: &str) -> Result<Time> {
        let error = || Error(format!("Can't read '{text}' as a date like 2021-07-01T00:00"));
        let (date, time) = text.split_once(['T', ' ']).unwrap_or((text, "0:0"));
        let numbers = |part: &str, separator: char| -> Result<Vec<f64>> {
            let parts = part.trim_end_matches('Z').split(separator);
            parts.map(|x| x.trim().parse().map_err(|_| error())).collect()
        };
        let date = numbers(date, '-')?;
        let time = numbers(time, ':')?;
        if date.len() != 3 || time.is_empty() {
            return Err(error());
        }
        let (year, month, day) = (date[0] as i64, date[1] as i64, date[2] as i64);
        if !(1..=12).contains(&month) || !(1..=self.days_in_month(year, month)).contains(&day) {
            return Err(error());
        }
        let years = if year >= 1900 { 1900..year } else { year..1900 };
        let sign = if year >= 1900 { 1 } else { -1 };
        let days = sign * years.map(|y| self.days_in_year(y)).sum::<i64>()
            + (1..month).map(|m| self.days_in_month(year, m)).sum::<i64>()
            + day
            - 1;
        let seconds: f64 = time.iter().zip([3600.0, 60.0, 1.0]).map(|(x, s)| x * s).sum();
        Ok(days * DAY + (seconds * 1000.0).round() as Time)
    }

    pub fn date(self, time: Time) -> Date {
        let mut days = time.div_euclid(DAY);
        let seconds = time.rem_euclid(DAY) / SECOND;
        let (mut year, mut month) = (1900, 1);
        while days < 0 {
            year -= 1;
            days += self.days_in_year(year);
        }
        while days >= self.days_in_year(year) {
            days -= self.days_in_year(year);
            year += 1;
        }
        while days >= self.days_in_month(year, month) {
            days -= self.days_in_month(year, month);
            month += 1;
        }
        Date {
            year,
            month,
            day: days + 1,
            hour: seconds / 3600,
            minute: seconds / 60 % 60,
            second: seconds % 60,
        }
    }

    /// For example `2021-07-01T00:00`.
    pub fn format(self, time: Time) -> String {
        let d = self.date(time);
        let (year, month, day, hour, minute) = (d.year, d.month, d.day, d.hour, d.minute);
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}")
    }

    /// Convert numbers with units such as `hours since 1900-01-01` to times.
    pub fn decode(self, numbers: &[f64], units: &str) -> Result<Vec<Time>> {
        let Some((unit, start)) = units.split_once(" since ") else {
            fail!("Can't read time units '{units}'");
        };
        let start = self.parse(start)?;
        let size = match unit.trim_end_matches('s') {
            "second" => SECOND,
            "minute" => 60 * SECOND,
            "hour" => 3600 * SECOND,
            "day" => DAY,
            _ => fail!("Can't read time units '{units}'"),
        };
        let convert = |x: &f64| start + (x * size as f64).round() as Time;
        Ok(numbers.iter().map(convert).collect())
    }
}

/// Read a length of time such as `1h`, `30min` or `1D`.
pub fn parse_frequency(text: &str) -> Result<Time> {
    let split = text.find(|c: char| !c.is_ascii_digit()).unwrap_or(text.len());
    let (number, unit) = text.split_at(split);
    let size = match unit {
        "h" | "H" => 3600 * SECOND,
        "min" | "T" => 60 * SECOND,
        "s" | "S" => SECOND,
        "D" | "d" => DAY,
        _ => fail!("Can't read '{text}' as a frequency like 1h, 30min or 1D"),
    };
    match if number.is_empty() { Ok(1) } else { number.parse::<i64>() } {
        Ok(number) if number > 0 => Ok(number * size),
        _ => fail!("Can't read '{text}' as a frequency like 1h, 30min or 1D"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_survive_a_round_trip_in_every_calendar() {
        for name in ["standard", "noleap", "all_leap", "360_day"] {
            let calendar = Calendar::from_name(name).unwrap();
            for text in ["1850-02-28T06:30", "1900-01-01T00:00", "2024-03-01T23:59"] {
                assert_eq!(calendar.format(calendar.parse(text).unwrap()), text, "{name}");
            }
        }
    }

    #[test]
    fn leap_days_depend_on_the_calendar() {
        let february = |name| {
            let calendar = Calendar::from_name(name).unwrap();
            let start = calendar.parse("2024-02-01").unwrap();
            (calendar.parse("2024-03-01").unwrap() - start) / DAY
        };
        assert_eq!(february("standard"), 29);
        assert_eq!(february("noleap"), 28);
        assert_eq!(february("360_day"), 30);
        // The number that Python gives for (date(2021, 7, 1) - date(1900, 1, 1)).days
        assert_eq!(Calendar::Standard.parse("2021-07-01").unwrap() / DAY, 44376);
    }

    #[test]
    fn mistakes_give_an_error() {
        assert!(Calendar::Standard.parse("2021-02-29").is_err());
        assert!(Calendar::Standard.parse("yesterday").is_err());
        assert!(parse_frequency("1 fortnight").is_err());
        assert!(parse_frequency("0h").is_err());
    }
}
