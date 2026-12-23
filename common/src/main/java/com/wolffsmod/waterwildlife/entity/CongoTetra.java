package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Congo tetra, Blauer Kongosalmler, tétra du Congo. Males trail long violet fins through the rivers of the rainforest. */
public class CongoTetra extends WildFish
{
    public CongoTetra(EntityType<? extends CongoTetra> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CONGO_TETRA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.congo_tetra.";
    }
}
