package com.wolffsmod.waterwildlife.guide;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.entity.Attendance;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.platform.Advancements;
import com.wolffsmod.waterwildlife.platform.Network;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import org.jetbrains.annotations.Nullable;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.Level;

/**
 * Writes down what a player sees and catches. The knowledge is the player's and not the book's, so it
 * outlives both, and any copy of the book shows it.
 */
public final class FieldGuide
{
    private static final String JOURNAL = WaterWildlife.MOD_ID + ":journal";
    /** The parts of what is sent to the player's game. */
    public static final String PAGES = "pages";
    public static final String WATERS = "waters";
    /** Where the book opens. Missing for the table of contents. */
    public static final String SPECIES = "species";
    private static final String REVEALED = WaterWildlife.MOD_ID + ":guide_revealed";
    /** Part of the greatest usual length of a species, giants aside, from which a catch counts as a big one. */
    private static final double BIG = 0.8;

    /** Whoever is this near when young appear is taken for their keeper. */
    private static final double KEEPER_DISTANCE = 24.0;

    private FieldGuide()
    {}

    public static Journal journalOf(ServerPlayer player)
    {
        return Journal.load(player.getPersistentData().getCompound(Player.PERSISTED_NBT_TAG).getCompound(JOURNAL));
    }

    /** Only what is below this tag stays with a player who dies. */
    private static void store(ServerPlayer player, Journal journal)
    {
        CompoundTag kept = player.getPersistentData().getCompound(Player.PERSISTED_NBT_TAG);
        kept.put(JOURNAL, journal.save());
        player.getPersistentData().put(Player.PERSISTED_NBT_TAG, kept);
    }

    /** Whether the guide shows this player every species. The journal stays as it is and goes on underneath. */
    static void reveal(ServerPlayer player, boolean revealed)
    {
        CompoundTag kept = player.getPersistentData().getCompound(Player.PERSISTED_NBT_TAG);
        choose(kept, revealed, WildlifeConfig.revealAllSpecies());
        player.getPersistentData().put(Player.PERSISTED_NBT_TAG, kept);
    }

    /** Only a choice that differs from the config is kept, so that everyone else follows the config when it changes. */
    static void choose(CompoundTag kept, boolean revealed, boolean byDefault)
    {
        if (revealed == byDefault)
            kept.remove(REVEALED);
        else
            kept.putBoolean(REVEALED, revealed);
    }

    static boolean isRevealed(CompoundTag kept, boolean byDefault)
    {
        return kept.contains(REVEALED) ? kept.getBoolean(REVEALED) : byDefault;
    }

    /** What the player reads in the guide: the journal, with all other species as if watched while they are revealed. */
    public static Journal pagesFor(ServerPlayer player)
    {
        // Loaded anew each time, so this does not write into what is saved.
        Journal pages = journalOf(player);
        if (isRevealed(player.getPersistentData().getCompound(Player.PERSISTED_NBT_TAG), WildlifeConfig.revealAllSpecies()))
            WildlifeEntities.species().forEach(species -> pages.watch(species.id()));
        return pages;
    }

    private static void open(ServerPlayer player, @Nullable WildAnimal animal)
    {
        CompoundTag contents = new CompoundTag();
        contents.put(PAGES, pagesFor(player).save());
        contents.put(WATERS, LocalWaters.save(LocalWaters.around(player)));
        if (animal != null)
            contents.putString(SPECIES, animal.species().id());
        Network.openGuide(player, contents);
    }

    /** Called again and again while the player keeps watching: the same species may be in another water by then. */
    static void watched(ServerPlayer player, WildAnimal fish)
    {
        WildSpecies species = fish.species();
        Journal journal = journalOf(player);
        if (journal.watch(species.id()))
        {
            store(player, journal);
            tell(player, Component.translatable("message.waterwildlife.new_species", species.type().get().getDescription()));
        }
        Attendance attendance = fish.attendance();
        if (attendance != null && !attendance.isOver() && journal.watch(Journal.keyOf(attendance.event())))
        {
            store(player, journal);
            tell(player, Component.translatable("message.waterwildlife.new_event", Component.translatable("event.waterwildlife." + attendance.event().id())));
        }
        Advancements.award(player, "first_sight", "watched");
        Advancements.award(player, "complete_guide", species.id());
        WaterKind water = WildlifeSpawner.of(player.serverLevel()).kindAt(player.serverLevel(), fish.blockPosition());
        if (water == WaterKind.RIVER || water == WaterKind.STILL || water == WaterKind.SWAMP || water == WaterKind.COAST)
            Advancements.award(player, "from_source_to_sea", water.id());
    }

    /** Whoever kills a wild fish has seen it, but no more than that. */
    public static void killed(ServerPlayer player, WildAnimal fish)
    {
        if (fish.isWild())
            watched(player, fish);
    }

    /** A fish that swam in this water is landed or put into a bucket. */
    public static void caught(ServerPlayer player, WildAnimal fish)
    {
        landed(player, fish.species(), fish.length());
        watched(player, fish);
    }

    /** A living fish took the bait. */
    public static void hooked(ServerPlayer player, WildAnimal fish)
    {
        caught(player, fish);
        Advancements.award(player, "at_the_bait", "caught");
    }

    /** A rod brings a fish, whether or not anybody saw it swim. */
    public static void landed(ServerPlayer player, WildSpecies species, double length)
    {
        Journal journal = journalOf(player);
        boolean isNew = journal.watch(species.id());
        if (!journal.land(species.id(), length, dayOf(player.level())))
            return;
        store(player, journal);
        Component name = species.type().get().getDescription();
        tell(player,
            isNew
                ? Component.translatable("message.waterwildlife.new_species", name)
                : Component.translatable("message.waterwildlife.longest_catch", name, FishStacks.size(species.biology(), (int) Math.round(length))));
        Advancements.award(player, "first_sight", "watched");
        Advancements.award(player, "complete_guide", species.id());
        if (length >= BIG * species.biology().usualMaxLength())
            Advancements.award(player, "a_big_one", "caught");
    }

    /** A hunter has caught its prey. */
    public static void struck(WildAnimal hunter)
    {
        for (Player player : hunter.level().players())
            if (player instanceof ServerPlayer witness && Watching.sees(witness, hunter))
                Advancements.award(witness, "the_strike", "seen");
    }

    /** Its young have just appeared. */
    public static void raised(WildAnimal parent)
    {
        for (Player player : parent.level().players())
            if (player instanceof ServerPlayer keeper && keeper.distanceToSqr(parent) < KEEPER_DISTANCE * KEEPER_DISTANCE)
                Advancements.award(keeper, "the_nursery", "raised");
    }

    /** Opens the book at the animal that the player looks at. Sneaking tells how that one fares instead if it is a kept one. */
    public static void consult(ServerPlayer player)
    {
        if (!player.isShiftKeyDown())
        {
            open(player, Watching.lookedAt(player, animal -> !animal.isHidden()));
            return;
        }
        WildAnimal kept = TankReport.lookedAt(player);
        if (kept == null)
            open(player, null);
        else
            TankReport.of(kept).forEach(line -> player.displayClientMessage(line, false));
    }

    /** The day that vanilla's debug screen shows. */
    private static long dayOf(Level level)
    {
        return level.getDayTime() / Level.TICKS_PER_DAY;
    }

    private static void tell(ServerPlayer player, Component text)
    {
        player.displayClientMessage(text, true);
    }
}
