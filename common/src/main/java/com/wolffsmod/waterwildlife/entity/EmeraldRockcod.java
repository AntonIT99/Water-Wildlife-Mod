package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Emerald rockcod, Smaragd-Antarktisdorsch, bocasson émeraude. Sits on the bottom below the ice of Antarctica. */
public class EmeraldRockcod extends WildFish
{
    public EmeraldRockcod(EntityType<? extends EmeraldRockcod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EMERALD_ROCKCOD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.emerald_rockcod.";
    }
}
