package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tiger barb, Sumatrabarbe, barbus de Sumatra. Restless shoals with four black bars. */
public class TigerBarb extends WildFish
{
    public TigerBarb(EntityType<? extends TigerBarb> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TIGER_BARB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tiger_barb.";
    }
}
