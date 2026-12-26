package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Inhabitant;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertEquals;

class ChaptersTest
{
    private record Fish(String id, Habitat habitat) implements Inhabitant
    {
        private Fish(String id, Realm... realms)
        {
            this(id, new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 1.0, 0.0, 1.0, 0, 1, 0.5, 8.0, 4, 4).nativeTo(realms));
        }

        @Override
        public double kilograms()
        {
            return 0.1;
        }

        @Override
        public boolean hunts(Inhabitant other)
        {
            return false;
        }
    }

    @Test
    void aSpeciesIsInEveryChapterItIsNativeToButHasItsPagesOnce()
    {
        Fish idol = new Fish("idol", Realm.WESTERN_PACIFIC);
        Fish bass = new Fish("bass", Realm.EASTERN_NORTH_AMERICA);
        Fish pike = new Fish("pike", Realm.EASTERN_NORTH_AMERICA, Realm.EUROPE);
        Chapters<Fish> chapters = new Chapters<>(List.of(idol, bass, pike), 7, 9, one -> true);
        // Africa and the others have none yet, and an empty chapter would be of no use.
        assertEquals(List.of(Realm.EUROPE, Realm.EASTERN_NORTH_AMERICA, Realm.WESTERN_PACIFIC), chapters.realms());
        assertEquals(List.of(pike), chapters.of(Realm.EUROPE));
        assertEquals(List.of(bass, pike), chapters.of(Realm.EASTERN_NORTH_AMERICA));
        assertEquals(List.of(pike, bass, idol), chapters.species());
    }

    @Test
    void aLongChapterGoesOnAndTheNextBeginsOnItsOwnPage()
    {
        List<Fish> many = IntStream.range(0, 17).mapToObj(number -> new Fish("fish" + number, number < 16 ? Realm.EAST_ASIA : Realm.EUROPE)).toList();
        Chapters<Fish> chapters = new Chapters<>(many, 7, 9, one -> true);
        assertEquals(List.of(1, 7, 9), chapters.pages().stream().map(page -> page.rows().size()).toList());
        assertEquals(List.of(true, true, false), chapters.pages().stream().map(Chapters.Page::first).toList());
        assertEquals(1, chapters.firstPage(Realm.EAST_ASIA));
        assertEquals(many.subList(7, 16), chapters.pages().get(2).rows());
        assertEquals(3, new Chapters<>(many.subList(0, 16), 5, 9, one -> true).pages().size());
    }

    @Test
    void aFilterShortensTheListsButNotTheBook()
    {
        List<Fish> many = IntStream.range(0, 17).mapToObj(number -> new Fish("fish" + number, number < 16 ? Realm.EAST_ASIA : Realm.EUROPE)).toList();
        Chapters<Fish> chapters = new Chapters<>(many, 7, 9, one -> one.id().endsWith("5"));
        // Europe keeps its page, though none is left on it.
        assertEquals(List.of(0, 2), chapters.pages().stream().map(page -> page.rows().size()).toList());
        assertEquals(1, chapters.firstPage(Realm.EAST_ASIA));
        assertEquals(16, chapters.of(Realm.EAST_ASIA).size());
        assertEquals(17, chapters.species().size());
    }
}
