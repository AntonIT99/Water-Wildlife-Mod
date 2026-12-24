package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Zebra shark, Zebrahai, requin-zèbre. Striped only while young, spotted when grown. */
public class ZebraShark extends WildFish
{
    public ZebraShark(EntityType<? extends ZebraShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ZEBRA_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.zebra_shark.";
    }
}
