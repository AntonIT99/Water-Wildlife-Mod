package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Norway lobster, Kaisergranat, langoustine. Lives in burrows in deep mud. */
public class NorwayLobster extends WildFish
{
    public NorwayLobster(EntityType<? extends NorwayLobster> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NORWAY_LOBSTER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.norway_lobster.";
    }
}
