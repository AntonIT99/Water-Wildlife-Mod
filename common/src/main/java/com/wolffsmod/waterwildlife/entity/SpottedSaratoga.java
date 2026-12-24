package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spotted saratoga, Gefleckter Barramundi, saratoga tacheté. Bony-tongue of the Fitzroy River. */
public class SpottedSaratoga extends WildFish
{
    public SpottedSaratoga(EntityType<? extends SpottedSaratoga> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPOTTED_SARATOGA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spotted_saratoga.";
    }
}
