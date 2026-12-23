package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blind cave tetra, Blinder Höhlensalmler, tétra aveugle. The cave form of the Mexican tetra. */
public class BlindCaveTetra extends WildFish
{
    public BlindCaveTetra(EntityType<? extends BlindCaveTetra> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLIND_CAVE_TETRA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blind_cave_tetra.";
    }
}
