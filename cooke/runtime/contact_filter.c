 


#include <mujoco/mujoco.h>
#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

static const uintptr_t *worlds = NULL;
static size_t world_count = 0;
static const unsigned char *blocked = NULL;
static size_t geom_count = 0;
static pthread_rwlock_t views_lock = PTHREAD_RWLOCK_INITIALIZER;

void contact_configure(const uintptr_t *models, size_t count,
                       const unsigned char *pairs, size_t ngeom) {
  pthread_rwlock_wrlock(&views_lock);
  worlds = models;
  world_count = count;
  blocked = pairs;
  geom_count = ngeom;
  pthread_rwlock_unlock(&views_lock);
}

int contact_filter(const mjModel *model, mjData *data, int first, int second) {
  (void)data;
  if (!(model->geom_contype[first] & model->geom_conaffinity[second]) &&
      !(model->geom_contype[second] & model->geom_conaffinity[first])) {
    return 1;
  }
  int result = 0;
  pthread_rwlock_rdlock(&views_lock);
  for (size_t i = 0; i < world_count; ++i) {
    if ((uintptr_t)model == worlds[i]) {
      result = blocked[(size_t)first * geom_count + (size_t)second];
      break;
    }
  }
  pthread_rwlock_unlock(&views_lock);
  return result;
}
