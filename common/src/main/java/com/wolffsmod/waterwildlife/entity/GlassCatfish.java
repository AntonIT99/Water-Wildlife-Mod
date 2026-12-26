package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Glass Catfish, Glaswels, Silure de verre. */
public class GlassCatfish extends WildFish
{
    public GlassCatfish(EntityType<? extends GlassCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GLASS_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.glass_catfish.";
    }
}
