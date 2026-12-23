package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

/** Finds the way between water and land for animals that live in both. */
final class Shore
{
    private static final int REACH = 4;
    private static final int PLACES_TO_TRY = 8;
    /** How deep it may be to walk ashore from there. */
    private static final int DEEPEST = 4;
    /** Of the land above the water, in blocks. */
    private static final int HIGHEST = 1;

    private Shore()
    {}

    /** A dry place on land close to the water it is in, or null if none was found this time. */
    @Nullable
    static Vec3 landNear(WildAnimal animal)
    {
        BlockPos.MutableBlockPos surface = animal.blockPosition().mutable();
        for (int depth = 0; isWater(animal.level(), surface); depth++)
        {
            if (depth > DEEPEST)
                return null;
            surface.move(Direction.UP);
        }
        return dryPlace(animal, surface, REACH);
    }

    /** Another dry place around one on land. */
    @Nullable
    static Vec3 besides(WildAnimal animal, int reach)
    {
        return dryPlace(animal, animal.blockPosition(), reach);
    }

    @Nullable
    private static Vec3 dryPlace(WildAnimal animal, BlockPos around, int reach)
    {
        var random = animal.getRandom();
        for (int i = 0; i < PLACES_TO_TRY; i++)
        {
            BlockPos.MutableBlockPos pos = around.offset(random.nextIntBetweenInclusive(-reach, reach), HIGHEST, random.nextIntBetweenInclusive(-reach, reach)).mutable();
            for (int down = 0; down <= HIGHEST + 1; down++, pos.move(Direction.DOWN))
            {
                Level level = animal.level();
                BlockPos ground = pos.below();
                if (level.getFluidState(pos).isEmpty() && level.getBlockState(pos).getCollisionShape(level, pos).isEmpty() && level.getBlockState(ground).isFaceSturdy(level, ground, Direction.UP))
                    return Vec3.atBottomCenterOf(pos);
            }
        }
        return null;
    }

    /** The nearest water, or null if there is none within reach. */
    @Nullable
    static Vec3 waterNear(WildAnimal animal)
    {
        return waterNear(animal, REACH + 2);
    }

    @Nullable
    static Vec3 waterNear(WildAnimal animal, int reach)
    {
        return BlockPos.findClosestMatch(animal.blockPosition(), reach, 2, pos -> isWater(animal.level(), pos)).map(Vec3::atBottomCenterOf).orElse(null);
    }

    private static boolean isWater(Level level, BlockPos pos)
    {
        return level.getFluidState(pos).is(FluidTags.WATER);
    }
}
