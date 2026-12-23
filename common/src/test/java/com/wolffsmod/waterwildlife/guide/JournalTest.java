package com.wolffsmod.waterwildlife.guide;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class JournalTest
{
    @Test
    void onlyALongerCatchReplacesTheLast()
    {
        Journal journal = new Journal();
        assertTrue(journal.land("perch", 34.1, 3L));
        assertFalse(journal.land("perch", 34.2, 4L));
        assertEquals(new Journal.Entry(34, 3L), journal.entry("perch"));
        assertTrue(journal.land("perch", 35.0, 5L));
        assertEquals(new Journal.Entry(35, 5L), journal.entry("perch"));
    }

    @Test
    void watchingDoesNotForgetACatch()
    {
        Journal journal = new Journal();
        assertTrue(journal.watch("pike"));
        assertFalse(journal.watch("pike"));
        assertFalse(journal.entry("pike").isCaught());
        journal.land("pike", 60.0, 1L);
        assertFalse(journal.watch("pike"));
        assertTrue(journal.entry("pike").isCaught());
    }

    @Test
    void savingKeepsBothKindsOfEntry()
    {
        Journal journal = new Journal();
        journal.watch("roach");
        journal.land("perch", 30.0, 7L);
        Journal loaded = Journal.load(journal.save());
        assertEquals(journal.entry("roach"), loaded.entry("roach"));
        assertEquals(journal.entry("perch"), loaded.entry("perch"));
        assertNull(loaded.entry("pike"));
    }
}
