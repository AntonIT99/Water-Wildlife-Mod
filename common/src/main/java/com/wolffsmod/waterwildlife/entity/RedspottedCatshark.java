package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Redspotted Catshark, Chilenischer Katzenhai, Roussette du Chili. */
public class RedspottedCatshark extends WildFish
{
    public RedspottedCatshark(EntityType<? extends RedspottedCatshark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.REDSPOTTED_CATSHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.redspotted_catshark.";
    }
}
