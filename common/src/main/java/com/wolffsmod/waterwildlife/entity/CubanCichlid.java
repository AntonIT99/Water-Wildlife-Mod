package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cuban Cichlid, Kuba-Buntbarsch, Cichlidé de Cuba. */
public class CubanCichlid extends WildFish
{
    public CubanCichlid(EntityType<? extends CubanCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CUBAN_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cuban_cichlid.";
    }
}
