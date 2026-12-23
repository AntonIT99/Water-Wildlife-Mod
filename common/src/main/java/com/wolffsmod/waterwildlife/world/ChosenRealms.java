package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.Realms;
import com.wolffsmod.waterwildlife.ecology.Waters;
import com.wolffsmod.waterwildlife.platform.LevelMemory;
import org.jetbrains.annotations.Nullable;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.ChunkPos;

import java.util.ArrayList;
import java.util.Collection;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Where an administrator has decided which realm a water belongs to, saved with the world. By cell, so that it
 * stays as it is when the config changes the size of the areas.
 */
public final class ChosenRealms extends LevelMemory implements Realms.Chosen
{
    private static final String NAME = WaterWildlife.MOD_ID + "_regions";

    private final Map<Waters, Map<Long, Realm>> cells = new EnumMap<>(Waters.class);

    public static ChosenRealms of(ServerLevel level)
    {
        return LevelMemory.of(level, NAME, ChosenRealms::new, ChosenRealms::load);
    }

    @Override
    @Nullable
    public Realm at(int cellX, int cellZ, Waters waters)
    {
        return this.cells.getOrDefault(waters, Map.of()).get(ChunkPos.asLong(cellX, cellZ));
    }

    /**
     * @param realm
     *            null to leave it to the seed again
     */
    void choose(Collection<Long> where, Waters waters, @Nullable Realm realm)
    {
        Map<Long, Realm> chosen = this.cells.computeIfAbsent(waters, key -> new HashMap<>());
        for (Long cell : where)
        {
            if (realm == null)
                chosen.remove(cell);
            else
                chosen.put(cell, realm);
        }
        setDirty();
    }

    // ---- saving

    @Override
    public void write(CompoundTag tag)
    {
        this.cells.forEach((waters, chosen) ->
        {
            Map<Realm, List<Long>> byRealm = new EnumMap<>(Realm.class);
            chosen.forEach((cell, realm) -> byRealm.computeIfAbsent(realm, key -> new ArrayList<>()).add(cell));
            CompoundTag realms = new CompoundTag();
            byRealm.forEach((realm, cells) -> realms.putLongArray(realm.name(), cells.stream().mapToLong(Long::longValue).sorted().toArray()));
            tag.put(waters.name(), realms);
        });
    }

    public static ChosenRealms load(CompoundTag tag)
    {
        ChosenRealms loaded = new ChosenRealms();
        for (Waters waters : Waters.values())
        {
            CompoundTag realms = tag.getCompound(waters.name());
            Map<Long, Realm> chosen = new HashMap<>();
            for (Realm realm : Realm.values())
                for (long cell : realms.getLongArray(realm.name()))
                    chosen.put(cell, realm);
            if (!chosen.isEmpty())
                loaded.cells.put(waters, chosen);
        }
        return loaded;
    }
}
