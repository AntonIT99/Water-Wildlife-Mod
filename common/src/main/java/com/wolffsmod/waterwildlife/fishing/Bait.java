package com.wolffsmod.waterwildlife.fishing;

import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.ecology.BaitDraw;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.world.AfterRain;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.projectile.FishingHook;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Lets the fish that really swim near a bobber come and look, and one of them bite.
 *
 * <p>
 * Vanilla's bobber waits, then shows a trail of bubbles, then dips. Its waiting stays as it is, so rain
 * and enchantments work as ever. The trail gives way to a living fish on its way to the bait, and what
 * is on the line when the bobber dips is that fish. Only where none is near does vanilla's trail come.
 */
public final class Bait
{
    private static final int LOOK_INTERVAL = 20;
    private static final double SIGHT = 10.0;
    private static final double LOST = 14.0;
    private static final int MOST_VISITORS = 5;
    private static final int MOST_AT_ONCE = 2;
    private static final double INTEREST = 0.6;
    /** Part of the bites that are no fish: vanilla's junk and treasure, 15 of 100. */
    private static final double NO_FISH = 0.15;
    private static final int LONGEST_APPROACH = 240;
    /** Below this level of the water a player is told that it is nearly empty. */
    private static final double FEW = 0.5;
    /** The bait hangs just under the bobber. */
    private static final double DEPTH = 0.15;

    private enum Phase
    {
        /** Vanilla counts down to the next bite while fish come to look. */
        WAITING,
        /** One of them comes to bite. */
        APPROACH,
        /** It hangs on the line. */
        BITE,
        /** Vanilla shows its trail and has a bite of its own. */
        VANILLA
    }

    private final FishingHook hook;
    private final RandomSource random;
    private final List<WildFish> visitors = new ArrayList<>();
    /** Fish that have looked at this bait once. Whoever did not care will not care a second later. */
    private final Set<WildFish> asked = new HashSet<>();
    private Phase phase = Phase.WAITING;
    private int untilLook;
    private int approachTicks;
    private boolean dipped;
    /** Whether fish were here and left the bait alone, so that something else has to be on the hook. */
    private boolean refused;
    private boolean hinted;
    @Nullable
    private WildFish biter;

    Bait(FishingHook hook)
    {
        this.hook = hook;
        this.random = hook.level().getRandom();
    }

    // ---- what a fish asks

    public Vec3 position()
    {
        return this.hook.position().add(0.0, -DEPTH, 0.0);
    }

    public boolean isBiter(WildAnimal fish)
    {
        return fish == this.biter;
    }

    /** Whether this fish still has a reason to be here. */
    public boolean holds(WildFish fish)
    {
        return !this.hook.isRemoved() && this.visitors.contains(fish);
    }

    /** Called by the fish once its mouth is at the bait. */
    public void take(WildFish fish)
    {
        if (this.phase != Phase.APPROACH || fish != this.biter)
            return;
        this.phase = Phase.BITE;
        this.dipped = false;
        // One tick left of vanilla's approach: in the next, the bobber splashes and dips.
        this.hook.timeUntilLured = 0;
        this.hook.timeUntilHooked = 1;
        fish.hold();
    }

    // ---- what the rod asks

    /** Takes the fish that hangs on the line out of the water, if there is one. */
    @Nullable
    WildFish land()
    {
        WildFish fish = this.biter;
        if (this.phase != Phase.BITE || fish == null || !fish.isAlive() || fish.isRemoved())
            return null;
        fish.release();
        fish.startle(position());
        fish.discard();
        waitAgain();
        return fish;
    }

    boolean isRefused()
    {
        return this.phase == Phase.VANILLA && this.refused;
    }

    @Override
    public String toString()
    {
        return this.phase + ", " + this.visitors.size() + " visitors";
    }

    // ---- the course of things

    void tick(ServerLevel level)
    {
        // Still flying, or lying on the shore. A bobbing one may leave the water for a moment.
        if (!isWater(level, 0.0) && !isWater(level, -0.5))
            return;
        this.visitors.removeIf(fish -> fish != this.biter && !isAttentive(fish));
        switch (this.phase)
        {
            case WAITING -> await(level);
            case APPROACH -> approach();
            case BITE -> bite();
            case VANILLA -> watchVanilla();
        }
    }

    private boolean isWater(ServerLevel level, double below)
    {
        return level.getFluidState(BlockPos.containing(this.hook.getX(), this.hook.getY() + below, this.hook.getZ())).is(FluidTags.WATER);
    }

    private boolean isAttentive(WildFish fish)
    {
        return fish.isAlive() && !fish.isRemoved() && fish.isInWater() && fish.threat() == null && !fish.isCaught() && fish.bait() == this && fish.distanceToSqr(this.hook) < LOST * LOST;
    }

    private void waitAgain()
    {
        this.phase = Phase.WAITING;
        this.biter = null;
        this.asked.clear();
        this.refused = false;
    }

    private void await(ServerLevel level)
    {
        if (this.hook.timeUntilHooked > 0)
        {
            double full = Catches.level(level, this.hook.blockPosition());
            hint(full);
            if (WildlifeConfig.fewerBites() && this.random.nextDouble() >= BaitDraw.bites(full) * AfterRain.bites(level, this.hook.blockPosition()))
                // Vanilla then draws a new wait, with all that shortens it.
                holdBackVanilla(0);
            else
                beginBite();
            return;
        }
        if (this.untilLook-- > 0)
            return;
        this.untilLook = LOOK_INTERVAL;
        if (this.visitors.size() < MOST_VISITORS)
            attract(level);
    }

    private void hint(double full)
    {
        if (this.hinted || full >= FEW || !WildlifeConfig.showHint() || this.hook.getPlayerOwner() == null)
            return;
        this.hinted = true;
        this.hook.getPlayerOwner().displayClientMessage(Component.translatable("message.waterwildlife.few_fish_left"), true);
    }

    private void attract(ServerLevel level)
    {
        List<WildFish> near = level.getEntitiesOfClass(WildFish.class, this.hook.getBoundingBox().inflate(SIGHT), this::couldCome);
        near.sort(Comparator.comparingDouble(this.hook::distanceToSqr));
        int more = MOST_AT_ONCE;
        for (WildFish fish : near)
        {
            if (more == 0 || this.visitors.size() >= MOST_VISITORS)
                return;
            this.asked.add(fish);
            boolean resting = fish.biology().activity().isResting(level);
            if (this.random.nextDouble() >= INTEREST * (resting ? BaitDraw.RESTING : 1.0) * AfterRain.bites(level, this.hook.blockPosition()) || !fish.hasLineOfSight(this.hook))
                continue;
            fish.lure(this);
            this.visitors.add(fish);
            more--;
        }
    }

    private boolean couldCome(WildFish fish)
    {
        return fish.isAlive() && fish.isWild() && fish.isInWater() && fish.threat() == null && !fish.isCaught() && fish.bait() == null && !fish.isHunting() && !this.asked.contains(fish)
            && !fish.biology().isSpared()
            // These do not leave the ground for a bait under the surface.
            && fish.biology().swimStyle() != SwimStyle.CRAWLING && fish.biology().swimStyle() != SwimStyle.BURROWING;
    }

    /** Vanilla has waited long enough. Who bites? */
    private void beginBite()
    {
        this.dipped = false;
        this.refused = !this.visitors.isEmpty() && this.random.nextDouble() < NO_FISH;
        if (this.refused || !chooseBiter())
            this.phase = Phase.VANILLA;
    }

    private boolean chooseBiter()
    {
        this.biter = this.visitors.stream().min(Comparator.comparingDouble(this.hook::distanceToSqr)).orElse(null);
        if (this.biter == null)
            return false;
        this.phase = Phase.APPROACH;
        this.approachTicks = 0;
        holdBackVanilla(200);
        return true;
    }

    /** As long as it waits, vanilla shows no trail. */
    private void holdBackVanilla(int ticks)
    {
        this.hook.timeUntilHooked = 0;
        this.hook.timeUntilLured = ticks;
    }

    private void approach()
    {
        holdBackVanilla(200);
        if (this.biter != null && isAttentive(this.biter) && this.approachTicks++ < LONGEST_APPROACH)
            return;
        // Frightened away, or it cannot get here. Another one may.
        this.visitors.remove(this.biter);
        if (chooseBiter())
            return;
        waitAgain();
        holdBackVanilla(Mth.nextInt(this.random, 60, 200));
    }

    private void bite()
    {
        WildFish fish = this.biter;
        if (fish == null || !fish.isAlive() || fish.isRemoved())
        {
            // Someone killed it on the line.
            this.visitors.remove(fish);
            this.hook.timeUntilHooked = 0;
            this.hook.nibble = Math.min(this.hook.nibble, 1);
            waitAgain();
            return;
        }
        if (this.hook.nibble > 0)
        {
            this.dipped = true;
        }
        else if (this.dipped)
        {
            // Too late: it spits the bait out and is gone, and so are the others.
            fish.release();
            fish.dash(fish.heading().scale(-1.0).add(0.0, -0.4, 0.0));
            fish.startle(position());
            this.visitors.remove(fish);
            waitAgain();
            return;
        }
        fish.hold();
        fish.setXRot(Mth.approachDegrees(fish.getXRot(), -20.0F, 4.0F));
        Vec3 place = fish.position().add(position().subtract(fish.mouth()));
        fish.setPos(place.x, place.y, place.z);
    }

    private void watchVanilla()
    {
        if (this.hook.nibble > 0)
            this.dipped = true;
        else if (this.dipped)
            waitAgain();
    }
}
