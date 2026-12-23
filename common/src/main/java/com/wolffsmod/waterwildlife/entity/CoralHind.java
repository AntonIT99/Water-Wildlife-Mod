package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Coral hind, Juwelen-Zackenbarsch, vieille de corail. */
public class CoralHind extends WildFish
{
    public CoralHind(EntityType<? extends CoralHind> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CORAL_HIND;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.coral_hind.";
    }
}
