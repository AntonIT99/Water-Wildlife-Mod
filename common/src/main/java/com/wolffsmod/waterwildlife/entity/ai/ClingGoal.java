package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.Grip;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.Comparator;
import java.util.EnumSet;
import java.util.Objects;

/** Swims up to a larger animal and takes hold of it. From then on the {@link Grip} decides, and no goal runs. */
public class ClingGoal extends Goal
{
    private static final int LOOK_INTERVAL = 100;
    private static final double SIGHT = 10.0;
    /** One that swims away faster is not worth the effort, in ticks. */
    private static final int LONGEST_CHASE = 300;
    /** The last bit it is drawn along. */
    private static final double REACH = 0.4;

    private final WildFish fish;
    private int untilLook;
    private int ticksLeft;
    @Nullable
    private WildAnimal host;

    public ClingGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilLook-- > 0 || !this.fish.isInWater() || this.fish.threat() != null || !grip().isFree())
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        this.host = this.fish.level().getEntitiesOfClass(WildAnimal.class, this.fish.getBoundingBox().inflate(SIGHT), this::isHost).stream().min(Comparator.comparingDouble(this.fish::distanceToSqr))
            .filter(this.fish::hasLineOfSight).orElse(null);
        return this.host != null;
    }

    /** Not kept, because goals are made before the grip is. */
    private Grip grip()
    {
        return Objects.requireNonNull(this.fish.grip());
    }

    private boolean isHost(WildAnimal other)
    {
        return other != this.fish && grip().suits(other) && (this.fish.tank() == null || this.fish.tank().contains(other.blockPosition()));
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.host != null && this.ticksLeft > 0 && this.fish.isInWater() && this.fish.threat() == null && grip().isFree() && grip().suits(this.host);
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.ticksLeft = LONGEST_CHASE;
        this.fish.halt();
    }

    @Override
    public void stop()
    {
        this.host = null;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        if (this.host == null)
            return;
        this.ticksLeft--;
        Vec3 place = grip().destination(this.host);
        if (this.fish.position().distanceTo(place) < Math.max(REACH, 0.6 * this.fish.lengthInBlocks()))
            grip().takeHold(this.host);
        else
            this.fish.getMoveControl().setWantedPosition(place.x, place.y, place.z, Math.min(0.7 * this.fish.burst(), 6.0));
    }
}
