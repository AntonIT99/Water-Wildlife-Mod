package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Silver cyprinid, Viktoriasee-Sardine, sardine du lac Victoria. Dried by the shore as dagaa or omena. */
public class SilverCyprinid extends WildFish
{
    public SilverCyprinid(EntityType<? extends SilverCyprinid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SILVER_CYPRINID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.silver_cyprinid.";
    }
}
