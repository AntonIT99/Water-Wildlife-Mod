package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.tags.FluidTags;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ganges river dolphin, Gangesdelfin, dauphin du Gange. All but blind, it swims on its side over the bottom and finds everything by echo. */
public class GangesRiverDolphin extends WildFish
{
    /** How many blocks of water below the surface it swims upright in. */
    private static final int UPRIGHT_LAYER = 2;

    public GangesRiverDolphin(EntityType<? extends GangesRiverDolphin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GANGES_RIVER_DOLPHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ganges_river_dolphin.";
    }

    /** Down there it swims on its side and feels its way over the bottom with one flipper. Near the surface it is upright, or it could not blow. */
    @Override
    public String currentAnimation()
    {
        String usual = super.currentAnimation();
        boolean isDeep = !isInBook() && isInWater() && level().getFluidState(blockPosition().above(UPRIGHT_LAYER)).is(FluidTags.WATER);
        return isDeep && usual.equals(animationPrefix() + "swim") ? animationPrefix() + "side" : usual;
    }
}
