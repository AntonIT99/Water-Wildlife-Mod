package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.entity.Attendance;
import com.wolffsmod.waterwildlife.entity.WhaleFall;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Brings an animal back to the place of the event it came for. At a dead whale it goes from one part of the body to the next and feeds. */
public class AttendGoal extends Goal
{
    private static final int LONGEST_WAY = 600;
    private static final int SHORTEST_MEAL = 80;
    private static final int LONGEST_MEAL = 300;
    private static final int SHORTEST_PAUSE = 40;
    private static final int LONGEST_PAUSE = 400;
    private static final double HASTE = 1.3;
    /** How far from its goal it is there, in blocks and in body lengths. */
    private static final double ARRIVED = 0.8;
    private static final double ARRIVED_LENGTHS = 0.6;
    private static final double ABOVE_PLACE = 3.0;

    private final WildAnimal animal;
    @Nullable
    private Vec3 goal;
    private int untilGivenUp;
    private int meal;
    private int pause;

    public AttendGoal(WildAnimal animal)
    {
        this.animal = animal;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        Attendance attendance = this.animal.attendance();
        if (attendance == null || attendance.isOver() || attendance.place() == null || !this.animal.isInWater())
            return false;
        if (this.pause > 0 && this.pause-- > 0)
            return false;
        BlockPos place = attendance.place();
        boolean isAway = !isWithin(place, attendance.event().spread());
        boolean feeds = attendance.event() == WaterEvent.WHALE_FALL;
        if (!isAway && !feeds)
        {
            this.pause = reducedTickDelay(SHORTEST_PAUSE);
            return false;
        }
        this.goal = choose(place, attendance.event());
        return this.goal != null;
    }

    private boolean isWithin(BlockPos place, double distance)
    {
        double x = this.animal.getX() - place.getX() - 0.5;
        double z = this.animal.getZ() - place.getZ() - 0.5;
        return x * x + z * z < distance * distance && Math.abs(this.animal.getY() - place.getY()) < distance;
    }

    @Nullable
    private Vec3 choose(BlockPos place, WaterEvent event)
    {
        RandomSource random = this.animal.getRandom();
        if (event == WaterEvent.WHALE_FALL)
            return WhaleFall.mealAt(this.animal.level(), place, random);
        double distance = event.spread() * 0.6 * Math.sqrt(random.nextDouble());
        double angle = random.nextDouble() * Math.PI * 2.0;
        Vec3 near = Vec3.atCenterOf(place).add(Math.cos(angle) * distance, random.nextDouble() * ABOVE_PLACE, Math.sin(angle) * distance);
        return this.animal.level().getFluidState(BlockPos.containing(near)).is(FluidTags.WATER) ? near : Vec3.atCenterOf(place);
    }

    @Override
    public boolean canContinueToUse()
    {
        Attendance attendance = this.animal.attendance();
        return this.goal != null && attendance != null && !attendance.isOver() && this.animal.isInWater() && this.untilGivenUp > 0;
    }

    @Override
    public void start()
    {
        this.untilGivenUp = adjustedTickDelay(LONGEST_WAY);
        this.meal = adjustedTickDelay(this.animal.getRandom().nextIntBetweenInclusive(SHORTEST_MEAL, LONGEST_MEAL));
        this.animal.goTo(this.goal, HASTE);
    }

    @Override
    public void tick()
    {
        this.untilGivenUp--;
        double reach = ARRIVED + ARRIVED_LENGTHS * this.animal.lengthInBlocks();
        if (this.animal.distanceToSqr(this.goal) > Mth.square(reach))
        {
            if (this.animal.getNavigation().isDone() && !this.animal.getMoveControl().hasWanted())
                this.animal.goTo(this.goal, HASTE);
            return;
        }
        boolean feeds = this.animal.attendance().event() == WaterEvent.WHALE_FALL && !this.animal.biology().isHuge();
        if (feeds && this.meal-- > 0)
        {
            this.animal.halt();
            return;
        }
        this.goal = null;
    }

    @Override
    public void stop()
    {
        this.animal.halt();
        this.goal = null;
        this.pause = reducedTickDelay(this.animal.getRandom().nextIntBetweenInclusive(SHORTEST_PAUSE, LONGEST_PAUSE));
    }
}
