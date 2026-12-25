package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Western tubenose goby, Marmorierte Grundel, gobie demi-lune. Its nostrils are two small tubes over the lip. */
public class WesternTubenoseGoby extends WildFish
{
    public WesternTubenoseGoby(EntityType<? extends WesternTubenoseGoby> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WESTERN_TUBENOSE_GOBY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.western_tubenose_goby.";
    }
}
