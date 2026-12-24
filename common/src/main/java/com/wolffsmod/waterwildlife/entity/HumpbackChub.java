package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Humpback chub, Buckeldöbel, chevesne à bosse. Lives in the canyons of the Colorado. */
public class HumpbackChub extends WildFish
{
    public HumpbackChub(EntityType<? extends HumpbackChub> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HUMPBACK_CHUB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.humpback_chub.";
    }
}
