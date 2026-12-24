package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.Comparator;
import java.util.EnumSet;

/**
 * Picks parasites off larger fish. The cleaner looks for them, not they for it: there are few cleaners and many others. One
 * that it calls comes to it and holds still, see {@link PoseGoal}.
 */
public class CleanGoal extends Goal
{
    private static final int LOOK_INTERVAL = 60;
    /** After one that did not come, so that another gets its turn. */
    private static final int PAUSE = 200;
    private static final double SIGHT = 8.0;
    /** As long the other may take to come, in ticks. */
    private static final int LONGEST_WAIT = 300;
    /** An estimate, as is how long it stays at one spot. */
    private static final int SHORTEST_CLEANING = 200;
    private static final int LONGEST_CLEANING = 500;
    private static final int AT_ONE_SPOT = 30;
    private static final double HASTE = 2.0;

    private final WildFish fish;
    private int untilLook;
    @Nullable
    private WildFish client;
    private boolean cleaning;
    private int ticksLeft;
    private int untilNextSpot;
    /** Along the body of the other from -1 to 1, across it and up. */
    private Vec3 spot = Vec3.ZERO;

    public CleanGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilLook-- > 0 || !this.fish.isInWater() || this.fish.threat() != null)
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        this.client = this.fish.level().getEntitiesOfClass(WildFish.class, this.fish.getBoundingBox().inflate(SIGHT), this::isClient).stream().min(Comparator.comparingDouble(this.fish::distanceToSqr))
            .filter(this.fish::hasLineOfSight).orElse(null);
        return this.client != null;
    }

    private boolean isClient(WildFish other)
    {
        return other != this.fish && other.wantsCleaning(this.fish) && (this.fish.tank() == null || this.fish.tank().contains(other.blockPosition()));
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.client != null && this.client.isAlive() && this.client.cleaner() == this.fish && this.ticksLeft > 0 && this.fish.isInWater() && this.fish.threat() == null;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.cleaning = false;
        this.ticksLeft = LONGEST_WAIT;
        this.fish.halt();
        if (this.client != null)
            this.client.visit(this.fish);
    }

    @Override
    public void stop()
    {
        if (this.client != null && this.client.cleaner() == this.fish)
        {
            if (this.cleaning && this.ticksLeft <= 0)
                this.client.cleaned();
            else
            {
                this.client.visit(null);
                this.untilLook = reducedTickDelay(PAUSE);
            }
        }
        this.client = null;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        WildFish other = this.client;
        if (other == null)
            return;
        this.ticksLeft--;
        if (!this.cleaning)
        {
            if (!PoseGoal.isThere(other, this.fish))
                return;
            this.cleaning = true;
            this.ticksLeft = this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_CLEANING, LONGEST_CLEANING);
            this.untilNextSpot = 0;
        }
        if (this.untilNextSpot-- <= 0)
        {
            RandomSource random = this.fish.getRandom();
            this.untilNextSpot = AT_ONE_SPOT;
            this.spot = new Vec3(random.nextDouble() * 1.8 - 0.9, random.nextBoolean() ? 1.0 : -1.0, 0.2 + 0.7 * random.nextDouble());
        }
        Vec3 ahead = other.heading();
        Vec3 side = new Vec3(-ahead.z, 0.0, ahead.x).normalize();
        double across = 0.5 * other.biology().bodyWidth() * other.lengthInBlocks() + 0.6 * this.fish.lengthInBlocks();
        Vec3 place = other.position().add(ahead.scale(0.5 * other.bodyLength() * this.spot.x)).add(side.scale(across * this.spot.y)).add(0.0, other.getBbHeight() * this.spot.z, 0.0);
        this.fish.getMoveControl().setWantedPosition(place.x, place.y, place.z, HASTE);
    }
}
