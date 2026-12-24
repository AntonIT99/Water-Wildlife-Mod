package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common prawn, Sägegarnele, bouquet. Glassy and striped, picks over rocks and seaweed in small groups. */
public class CommonPrawn extends WildFish
{
    public CommonPrawn(EntityType<? extends CommonPrawn> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_PRAWN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_prawn.";
    }
}
